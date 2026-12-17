from __future__ import annotations

import torch

DIVERGENCES = ("jsd", "forward_kl", "reverse_kl")


def elementwise_divergence_from_log_probs(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    kind: str = "jsd",
    beta: float = 0.5,
) -> torch.Tensor:
    if student_log_probs.shape != teacher_log_probs.shape:
        raise ValueError(f"shape mismatch: {student_log_probs.shape} != {teacher_log_probs.shape}")
    if kind not in DIVERGENCES:
        raise ValueError(f"unknown divergence {kind!r}; choose from {DIVERGENCES}")
    student = student_log_probs.float()
    teacher = teacher_log_probs.detach().float()
    if kind == "forward_kl":
        return teacher.exp() * (teacher - student)
    if kind == "reverse_kl":
        return student.exp() * (student - teacher)
    if not 0.0 < beta < 1.0:
        raise ValueError("JSD beta must satisfy 0 < beta < 1")
    log_beta = torch.tensor(beta, device=student.device).log()
    log_one_minus_beta = torch.tensor(1.0 - beta, device=student.device).log()
    mixture = torch.logsumexp(torch.stack((student + log_one_minus_beta, teacher + log_beta)), dim=0)
    student_kl = student.exp() * (student - mixture)
    teacher_kl = teacher.exp() * (teacher - mixture)
    return (1.0 - beta) * student_kl + beta * teacher_kl


def divergence_from_log_probs(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    kind: str = "jsd",
    beta: float = 0.5,
    pointwise_clip: float | None = None,
) -> torch.Tensor:
    elementwise = elementwise_divergence_from_log_probs(student_log_probs, teacher_log_probs, kind, beta)
    if pointwise_clip is not None:
        if pointwise_clip <= 0:
            raise ValueError("pointwise_clip must be positive when set")
        elementwise = elementwise.clamp(max=pointwise_clip)
    return elementwise.sum(dim=-1)


def divergence_from_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    kind: str = "jsd",
    beta: float = 0.5,
    temperature: float = 1.0,
    pointwise_clip: float | None = None,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return divergence_from_log_probs(
        torch.log_softmax(student_logits.float() / temperature, dim=-1),
        torch.log_softmax(teacher_logits.detach().float() / temperature, dim=-1),
        kind=kind,
        beta=beta,
        pointwise_clip=pointwise_clip,
    )


def masked_mean(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    selected = values[mask.bool()]
    if selected.numel() == 0:
        return values.sum() * 0.0
    return selected.mean()
