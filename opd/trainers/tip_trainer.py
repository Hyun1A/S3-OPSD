from __future__ import annotations

from opd.objectives.distillation_loss import distillation_loss
from opd.objectives.tip_selection import TIPConfig, tip_select

from .opsd_trainer import OPSDTrainer


class TIPTrainer(OPSDTrainer):
    _tag_names = ["trl", "opsd", "tip"]
    _name = "TIP"

    def __init__(self, *args, tip_retention_ratio: float = 0.5, tip_entropy_clip_quantile: float = 0.98,
                 tip_div_clip_quantile: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.tip_config = TIPConfig(
            retention_ratio=tip_retention_ratio,
            entropy_clip_quantile=tip_entropy_clip_quantile,
            div_clip_quantile=tip_div_clip_quantile,
            temperature=self.temperature,
            chunk_size=int(self.divergence_token_chunk_size) or 128,
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        student_logits, teacher_logits, labels = self.student_and_teacher_logits(model, inputs)
        selection = tip_select(student_logits.detach(), teacher_logits, labels != -100, self.tip_config)
        for key, value in selection.stats.items():
            self._metrics["train"][key].append(float(value))
        loss = distillation_loss(
            student_logits, teacher_logits, labels.masked_fill(~selection.keep, -100),
            divergence=self.divergence, beta=self.beta, temperature=self.temperature,
            token_chunk_size=self.divergence_token_chunk_size, token_clip=self.token_clip)
        return (loss, None) if return_outputs else loss
