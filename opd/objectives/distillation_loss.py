from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from .divergences import divergence_from_logits, masked_mean


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor | None,
    divergence: str = "forward_kl",
    beta: float = 0.5,
    temperature: float = 1.0,
    token_chunk_size: int | None = None,
    token_clip: float | None = None,
) -> torch.Tensor:
    if token_clip is not None and token_clip <= 0:
        raise ValueError("token_clip must be positive when set")

    def per_token(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        return divergence_from_logits(
            student, teacher, kind=divergence, beta=beta, temperature=temperature,
            pointwise_clip=token_clip,
        )

    if token_chunk_size is None or token_chunk_size <= 0:
        mask = None if labels is None else labels != -100
        return masked_mean(per_token(student_logits, teacher_logits), mask)
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have identical shapes")
    if labels is not None and labels.shape != student_logits.shape[:-1]:
        raise ValueError("labels must match logits without the vocabulary dimension")

    numerator = student_logits.new_zeros((), dtype=torch.float32)
    denominator = 0
    length = student_logits.shape[-2]
    for start in range(0, length, token_chunk_size):
        stop = min(length, start + token_chunk_size)
        values = checkpoint(
            per_token,
            student_logits[..., start:stop, :],
            teacher_logits[..., start:stop, :],
            use_reentrant=False,
        )
        if labels is None:
            numerator = numerator + values.sum()
            denominator += values.numel()
        else:
            mask = labels[..., start:stop] != -100
            numerator = numerator + values[mask].sum()
            denominator += int(mask.sum().item())
    if denominator == 0:
        return student_logits.sum() * 0.0
    return numerator / denominator
