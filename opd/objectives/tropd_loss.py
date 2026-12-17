from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch.utils.checkpoint import checkpoint

TRUST_ESTIMATORS = ("k1", "full")


@dataclass
class TrOPDConfig:
    beta: float = 0.001
    topk: int = 64
    trust_estimator: str = "k1"
    temperature: float = 1.0
    chunk_size: int = 128

    def __post_init__(self) -> None:
        if self.beta < 0 or self.topk <= 0:
            raise ValueError("beta must be non-negative and topk positive")
        if self.trust_estimator not in TRUST_ESTIMATORS:
            raise ValueError(f"unknown trust_estimator {self.trust_estimator!r}")
        if self.temperature <= 0 or self.chunk_size <= 0:
            raise ValueError("temperature and chunk_size must be positive")


@dataclass
class TrOPDLossOutput:
    loss: torch.Tensor
    stats: dict[str, float] = field(default_factory=dict)


def cosine_prefix_fraction(step_index: int, horizon: int) -> float:
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if step_index <= 0:
        return 1.0
    if step_index >= horizon:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * step_index / horizon))


def prefix_length(trajectory_length: int, fraction: float) -> int:
    return min(trajectory_length, int(trajectory_length * fraction))


def region_masks(valid: torch.Tensor, prefix_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    valid = valid.bool()
    pos = torch.arange(valid.shape[1], device=valid.device).unsqueeze(0)
    prefix = valid & (pos < prefix_lengths.to(valid.device).unsqueeze(1))
    return prefix, valid & ~prefix


@torch.no_grad()
def _log_ratio(student_logits, teacher_logits, ids, temperature):
    s_lp = torch.log_softmax(student_logits.float() / temperature, dim=-1)
    t_lp = torch.log_softmax(teacher_logits.float() / temperature, dim=-1)
    s_x = s_lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    t_x = t_lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return t_x - s_x


def _chunk_loss_sums(student_logits, teacher_logits, ids, accept, on_mask, prefix_mask, cfg):
    s_lp = torch.log_softmax(student_logits.float() / cfg.temperature, dim=-1)
    t_lp = torch.log_softmax(teacher_logits.detach().float() / cfg.temperature, dim=-1)
    s_x = s_lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    t_x = t_lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp(s_x - s_x.detach())
    if cfg.trust_estimator == "k1":
        trust = (s_x - t_x).detach() * ratio
    else:
        trust = (s_lp.exp() * (s_lp - t_lp)).sum(-1)
    k = min(cfg.topk, t_lp.shape[-1])
    t_topk_lp, t_topk_idx = torch.topk(t_lp, k, dim=-1)
    s_topk_lp = s_lp.gather(-1, t_topk_idx)
    outlier = (t_topk_lp.exp() * (t_topk_lp - s_topk_lp)).sum(-1)
    on_tok = torch.where(accept, trust, outlier)
    on_sum = (on_tok * on_mask.to(on_tok.dtype)).sum()
    off_tok = t_x - s_x
    off_sum = (off_tok * prefix_mask.to(off_tok.dtype)).sum()
    return on_sum, off_sum


def tropd_loss(student_logits, teacher_logits, sampled_ids, on_mask, prefix_mask, cfg: TrOPDConfig,
               generator: torch.Generator | None = None) -> TrOPDLossOutput:
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("logits must be (B, L, V) with identical shapes")
    on_mask, prefix_mask = on_mask.bool(), prefix_mask.bool()
    ids = sampled_ids.long().clamp(min=0)
    length = student_logits.shape[1]

    log_ratio = torch.cat([
        _log_ratio(student_logits[:, a:a + cfg.chunk_size].detach(),
                   teacher_logits[:, a:a + cfg.chunk_size].detach(),
                   ids[:, a:a + cfg.chunk_size], cfg.temperature)
        for a in range(0, length, cfg.chunk_size)], dim=1)
    u = torch.rand(log_ratio.shape, generator=generator, device=log_ratio.device, dtype=torch.float32)
    accept = log_ratio.float().exp() > u

    on_sum = student_logits.new_zeros((), dtype=torch.float32)
    off_sum = student_logits.new_zeros((), dtype=torch.float32)
    for a in range(0, length, cfg.chunk_size):
        b = min(length, a + cfg.chunk_size)
        s, o = checkpoint(
            _chunk_loss_sums, student_logits[:, a:b], teacher_logits[:, a:b], ids[:, a:b],
            accept[:, a:b], on_mask[:, a:b], prefix_mask[:, a:b], cfg, use_reentrant=False)
        on_sum = on_sum + s
        off_sum = off_sum + o

    n_on, n_prefix = int(on_mask.sum().item()), int(prefix_mask.sum().item())
    zero = student_logits.sum() * 0.0
    denom = n_on + n_prefix
    loss = (on_sum + cfg.beta * off_sum) / denom if denom else zero
    stats = {
        "tropd/n_on_tokens": float(n_on),
        "tropd/n_prefix_tokens": float(n_prefix),
        "tropd/trust_frac": (int((on_mask & accept).sum().item()) / n_on) if n_on else float("nan"),
    }
    return TrOPDLossOutput(loss=loss, stats=stats)
