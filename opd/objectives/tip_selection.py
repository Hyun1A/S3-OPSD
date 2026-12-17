from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .divergences import divergence_from_log_probs


@dataclass
class TIPConfig:
    retention_ratio: float = 0.5
    entropy_clip_quantile: float = 0.98
    div_clip_quantile: float = 1.0
    temperature: float = 1.0
    chunk_size: int = 128

    def __post_init__(self) -> None:
        if not 0.0 < self.retention_ratio <= 1.0:
            raise ValueError("retention_ratio must be in (0, 1]")
        for name in ("entropy_clip_quantile", "div_clip_quantile"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.temperature <= 0 or self.chunk_size <= 0:
            raise ValueError("temperature and chunk_size must be positive")


@dataclass
class TIPSelection:
    keep: torch.Tensor
    stats: dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def entropy_and_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have identical shapes")
    log_vocab = math.log(student_logits.shape[-1])
    length = student_logits.shape[-2]
    entropies, divergences = [], []
    for start in range(0, length, chunk_size):
        stop = min(length, start + chunk_size)
        s_lp = torch.log_softmax(student_logits[..., start:stop, :].float() / temperature, dim=-1)
        t_lp = torch.log_softmax(teacher_logits[..., start:stop, :].float() / temperature, dim=-1)
        entropies.append(-(s_lp.exp() * s_lp).sum(dim=-1) / log_vocab)
        divergences.append(divergence_from_log_probs(s_lp, t_lp, kind="reverse_kl"))
        del s_lp, t_lp
    return torch.cat(entropies, dim=-1), torch.cat(divergences, dim=-1)


def clip_and_minmax(values: torch.Tensor, valid: torch.Tensor, clip_quantile: float = 1.0) -> torch.Tensor:
    values = values.float()
    out = torch.zeros_like(values)
    picked = values[valid]
    if picked.numel() == 0:
        return out
    if clip_quantile < 1.0:
        cap = torch.quantile(picked, clip_quantile).item()
        values = values.clamp(max=cap)
        picked = values[valid]
    lo, hi = picked.min(), picked.max()
    span = hi - lo
    if span.item() > 0:
        out = torch.where(valid, (values - lo) / span, out)
    return out


def select_per_sequence(score: torch.Tensor, valid: torch.Tensor, retention_ratio: float) -> torch.Tensor:
    keep = torch.zeros_like(valid, dtype=torch.bool)
    if retention_ratio >= 1.0:
        return valid.clone()
    for i in range(score.shape[0]):
        idx = valid[i].nonzero(as_tuple=True)[0]
        m = idx.numel()
        if m == 0:
            continue
        k = max(1, int(math.floor(retention_ratio * m)))
        keep[i, idx[torch.topk(score[i, idx], k).indices]] = True
    return keep


def tip_select(student_logits: torch.Tensor, teacher_logits: torch.Tensor, valid: torch.Tensor,
               cfg: TIPConfig) -> TIPSelection:
    valid = valid.bool()
    entropy, divergence = entropy_and_divergence(
        student_logits, teacher_logits, cfg.temperature, cfg.chunk_size)
    entropy_hat = clip_and_minmax(entropy, valid, cfg.entropy_clip_quantile)
    divergence_hat = clip_and_minmax(divergence, valid, cfg.div_clip_quantile)
    score = entropy_hat + divergence_hat - entropy_hat * divergence_hat
    keep = select_per_sequence(score, valid, cfg.retention_ratio)
    n_valid, n_keep = int(valid.sum().item()), int(keep.sum().item())
    stats = {"tip/n_tokens": float(n_valid), "tip/n_selected": float(n_keep),
             "tip/frac_selected": (n_keep / n_valid) if n_valid else 0.0}
    if n_valid:
        stats["tip/entropy_mean_all"] = entropy[valid].mean().item()
        stats["tip/div_mean_all"] = divergence[valid].mean().item()
    if n_keep:
        stats["tip/entropy_mean_selected"] = entropy[keep].mean().item()
        stats["tip/div_mean_selected"] = divergence[keep].mean().item()
    return TIPSelection(keep=keep, stats=stats)
