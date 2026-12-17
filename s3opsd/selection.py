from __future__ import annotations

import torch


def importance_scores(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    tiny = torch.finfo(p.dtype).tiny
    den = p + q
    phi = q - p
    phi.div_(den.clamp_(min=tiny))
    del den
    phi_bar = torch.einsum("...v,...v->...", p, phi)
    phi.sub_(phi_bar.unsqueeze(-1))
    return torch.einsum("...v,...v->...", p * phi, phi)


def importance_scores_from_logits(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                                  temperature: float) -> torch.Tensor:
    p = torch.softmax(student_logits / temperature, dim=-1, dtype=torch.float32)
    q = torch.softmax(teacher_logits / temperature, dim=-1, dtype=torch.float32)
    return importance_scores(p, q)


def block_argmax_positions(scores: list[float], block: int) -> list[int]:
    if block <= 0:
        raise ValueError("block must be positive")
    out = []
    for start in range(0, len(scores), block):
        stop = min(start + block, len(scores))
        best = start
        for i in range(start + 1, stop):
            if float(scores[i]) > float(scores[best]):
                best = i
        out.append(best)
    return out
