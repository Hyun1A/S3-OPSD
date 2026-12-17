from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.utils.data import SequentialSampler
from transformers import AutoModelForCausalLM, Trainer

from opd.trainers.collator import SelfDistillationCollator
from opd.trainers.sdpo_trainer import SDPOTrainer

from .grading import grade
from .tasks import teacher_message

IGNORE_INDEX = -100


class MultiTaskCollator(SelfDistillationCollator):

    def messages(self, feature: dict) -> tuple[str, str]:
        return feature["problem"], teacher_message(feature["problem"], feature["solution"],
                                                   self.teacher_prompt_style)

    def __call__(self, features):
        batch = super().__call__(features)
        if all("record" in f for f in features):
            batch["records"] = [json.loads(f["record"]) for f in features]
        return batch


class MultiTaskSDPOTrainer(SDPOTrainer):

    def verify_rollouts(self, completion_texts, golds, inputs):
        rewards = []
        for text, record in zip(completion_texts, inputs["records"]):
            try:
                rewards.append(1.0 if grade("structured", text, {"record": record})["correct"] else 0.0)
            except Exception:
                rewards.append(0.0)
        return rewards

    def teacher_user_message(self, problem, solution, was_correct, inputs=None, index=None):
        parts = [f"{problem}\n"]
        if solution is not None:
            parts.append(f"Correct solution:\n{solution}\n")
        if not was_correct:
            parts.append("The following is feedback from your unsuccessful earlier attempt:\n"
                         "The answer was incorrect.\n")
        parts.append("Correctly solve the original question.")
        return "\n".join(parts)


class SupervisedCollator:

    def __init__(self, tokenizer, max_prompt_length: int = 20000, max_completion_length: int = 1024):
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.max_completion_length = max_completion_length

    def __call__(self, features):
        input_ids, labels = [], []
        for f in features:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": f["problem"]}], tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
            prompt_ids = self.tokenizer(prompt, add_special_tokens=False, truncation=True,
                                        max_length=self.max_prompt_length)["input_ids"]
            target = f["solution"].rstrip() + (self.tokenizer.eos_token or "")
            target_ids = self.tokenizer(target, add_special_tokens=False, truncation=True,
                                        max_length=self.max_completion_length)["input_ids"]
            input_ids.append(prompt_ids + target_ids)
            labels.append([IGNORE_INDEX] * len(prompt_ids) + list(target_ids))
        width = max(len(x) for x in input_ids)
        pad = self.tokenizer.pad_token_id
        return {
            "input_ids": torch.tensor([x + [pad] * (width - len(x)) for x in input_ids]),
            "attention_mask": torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in input_ids]),
            "labels": torch.tensor([y + [IGNORE_INDEX] * (width - len(y)) for y in labels]),
        }


class SupervisedTrainer(Trainer):

    def _get_train_sampler(self, *args, **kwargs):
        return SequentialSampler(self.train_dataset)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        target = labels[:, 1:]
        mask = target.ne(IGNORE_INDEX)
        log_probs = torch.nn.functional.log_softmax(outputs.logits[:, :-1, :].float(), dim=-1)
        nll = -log_probs.gather(-1, target.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1) * mask
        loss = nll.sum() / mask.sum().clamp(min=1)
        return (loss, outputs) if return_outputs else loss


def _trainable(trainer) -> dict:
    return {n: p for n, p in trainer.accelerator.unwrap_model(trainer.model).named_parameters() if p.requires_grad}


def snapshot_initial_policy(trainer, model_path: str | Path) -> dict:
    live = _trainable(trainer)
    dtype = next(iter(live.values())).dtype
    source = dict(AutoModelForCausalLM.from_pretrained(str(model_path), dtype=dtype,
                                                        attn_implementation="sdpa").named_parameters())
    return {n: source[n].data.detach().to(device=p.device, dtype=p.dtype).clone() for n, p in live.items()}


def freeze_output_head(trainer) -> None:
    model = trainer.accelerator.unwrap_model(trainer.model)
    for module in (model.get_input_embeddings(), model.get_output_embeddings()):
        for p in module.parameters():
            p.requires_grad_(False)


def install_fixed_teacher(trainer, model_path: str | Path) -> None:
    if not trainer.use_ema_teacher or float(trainer.ema_decay) != 1.0:
        raise RuntimeError("the fixed teacher is installed on a trainer built with EMA decay 1.0")
    trainer._ema_params = snapshot_initial_policy(trainer, model_path)


def install_reference(trainer, model_path: str | Path) -> None:
    snapshot = snapshot_initial_policy(trainer, model_path)
    model = trainer.accelerator.unwrap_model(trainer.model)

    @contextmanager
    def reference_context():
        saved = {}
        for name, param in model.named_parameters():
            if name in snapshot:
                saved[name] = param.data
                param.data = snapshot[name]
        try:
            yield
        finally:
            for name, param in model.named_parameters():
                if name in saved:
                    param.data = saved[name]

    model.disable_adapter = reference_context
    trainer.reference_snapshot = snapshot
