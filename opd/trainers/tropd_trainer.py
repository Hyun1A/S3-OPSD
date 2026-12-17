from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from opd.objectives.tropd_loss import (TrOPDConfig, cosine_prefix_fraction, prefix_length,
                                       region_masks, tropd_loss)

from .collator import SelfDistillationCollator
from .opsd_trainer import OPSDTrainer

PREFIX_SOURCES = ("teacher_rollouts", "reference_solution")


class TeacherRolloutStore:

    def __init__(self, path: str | Path, max_tokens: int):
        self.path = Path(path)
        meta = self.path.with_suffix(".meta.json")
        if not meta.is_file() or not json.loads(meta.read_text()).get("complete", False):
            raise RuntimeError(f"teacher rollouts at {self.path} are incomplete")
        self._ids: dict[int, np.ndarray] = {}
        self._pid: dict[int, int] = {}
        with self.path.open() as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    idx = int(row["schedule_index"])
                    self._ids[idx] = np.asarray(row["token_ids"][:max_tokens], dtype=np.int32)
                    self._pid[idx] = int(row["pid"])

    def get(self, schedule_index: int, pid: int) -> list[int]:
        idx = int(schedule_index)
        if self._pid[idx] != int(pid):
            raise ValueError(f"teacher rollout pid mismatch at schedule_index {idx}")
        return self._ids[idx].tolist()


class TrOPDCollator:

    def __init__(self, base, prefix_source: str, tokenizer, max_prefix_tokens: int,
                 store: TeacherRolloutStore | None = None):
        self.base = base
        self.prefix_source = prefix_source
        self.tokenizer = tokenizer
        self.max_prefix_tokens = int(max_prefix_tokens)
        self.store = store

    def trajectory(self, feature: dict) -> list[int]:
        if self.prefix_source == "teacher_rollouts":
            return self.store.get(feature["schedule_index"], feature["pid"])
        ids = self.tokenizer(str(feature["solution"]), add_special_tokens=False)["input_ids"]
        return list(ids[:self.max_prefix_tokens])

    def __call__(self, features):
        batch = self.base(features)
        batch["tropd_trajectories"] = [self.trajectory(f) for f in features]
        return batch


class TrOPDTrainer(OPSDTrainer):
    _tag_names = ["trl", "opsd", "tropd"]
    _name = "TrOPD"

    def __init__(self, *args, tropd_beta: float = 0.001, tropd_topk: int = 64,
                 tropd_trust_estimator: str = "k1", tropd_prefix_source: str = "reference_solution",
                 tropd_teacher_rollouts: str = "", tropd_prefix_horizon: int = 0,
                 tropd_max_prefix_tokens: int = 0, tropd_base_collator=None, **kwargs):
        if tropd_prefix_source not in PREFIX_SOURCES:
            raise ValueError(f"unknown tropd_prefix_source {tropd_prefix_source!r}")
        args, tokenizer = kwargs["args"], kwargs["processing_class"]
        max_prefix = int(tropd_max_prefix_tokens) or int(args.max_completion_length)
        store = (TeacherRolloutStore(tropd_teacher_rollouts, max_prefix)
                 if tropd_prefix_source == "teacher_rollouts" else None)
        base = tropd_base_collator or SelfDistillationCollator(
            tokenizer, max_length=args.max_length,
            student_thinking=kwargs.get("student_thinking", False),
            teacher_thinking=kwargs.get("teacher_thinking", True),
            teacher_prompt_style=kwargs.get("teacher_prompt_style", "opsd"))
        kwargs["data_collator"] = TrOPDCollator(base, tropd_prefix_source, tokenizer, max_prefix, store)
        super().__init__(*args, **kwargs)
        self.tropd_config = TrOPDConfig(
            beta=tropd_beta, topk=tropd_topk, trust_estimator=tropd_trust_estimator,
            temperature=self.temperature, chunk_size=int(self.divergence_token_chunk_size) or 128)
        self.prefix_horizon = int(tropd_prefix_horizon) or int(self.args.max_steps)
        self._generator: torch.Generator | None = None
        self._rng_step, self._rng_micro = -1, 0

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        self._signature_columns += [c for c in ("schedule_index", "pid") if c not in self._signature_columns]

    def _trust_region_generator(self, device) -> torch.Generator:
        step = int(self.state.global_step)
        if step != self._rng_step:
            self._rng_step, self._rng_micro = step, 0
        else:
            self._rng_micro += 1
        if self._generator is None or self._generator.device != device:
            self._generator = torch.Generator(device=device)
        seed = (int(self.args.seed) * 1_000_003 + int(self.accelerator.process_index) * 7_919
                + step * 131 + self._rng_micro) % (2 ** 62)
        self._generator.manual_seed(seed)
        return self._generator

    def _generate_on_policy_outputs_vllm(self, inputs):
        tokenizer = self.processing_class
        device = self.accelerator.device
        pad_id = tokenizer.pad_token_id
        prompts = inputs["student_prompts"]
        prompt_lengths = inputs["student_prompt_lengths_per_example"]
        trajectories = inputs["tropd_trajectories"]
        alpha = cosine_prefix_fraction(int(self.state.global_step) + 1, self.prefix_horizon)
        prefix_lens = [prefix_length(len(t), alpha) for t in trajectories]
        prefixes = [list(t[:n]) for t, n in zip(trajectories, prefix_lens)]
        requests = [{"prompt_token_ids": prompts[i, :int(prompt_lengths[i])].tolist() + prefixes[i]}
                    for i in range(prompts.shape[0])]
        outputs = self.vllm_engine.generate(requests, sampling_params=self.sampling_params(), use_tqdm=False)
        continuations = [list(o.outputs[0].token_ids)[:self.args.max_completion_length] for o in outputs]

        completions = [p + c for p, c in zip(prefixes, continuations)]
        width = max(1, max(len(c) for c in completions))
        completion_ids = torch.full((len(completions), width), pad_id, dtype=prompts.dtype, device=prompts.device)
        for i, c in enumerate(completions):
            if c:
                completion_ids[i, :len(c)] = torch.tensor(c, dtype=prompts.dtype, device=prompts.device)
        input_ids = torch.cat([prompts, completion_ids], dim=1).to(device)
        attention_mask = torch.ones_like(input_ids)
        attention_mask[input_ids == pad_id] = 0
        inputs["tropd_prefix_lengths"] = torch.tensor(prefix_lens, dtype=torch.long, device=device)
        self._metrics["train"]["tropd/prefix_fraction"].append(float(alpha))

        prompt_texts = tokenizer.batch_decode(prompts, skip_special_tokens=False)
        completion_texts = [tokenizer.decode(c, skip_special_tokens=False) for c in completions]
        return input_ids, attention_mask, prompt_texts, completion_texts

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        s_len = inputs["student_prompt_length"]
        sampled_ids = inputs["student_input_ids"][:, s_len:]
        student_logits, teacher_logits, labels = self.student_and_teacher_logits(model, inputs)
        prefix_mask, on_mask = region_masks(labels != -100, inputs["tropd_prefix_lengths"])
        out = tropd_loss(student_logits, teacher_logits, sampled_ids, on_mask, prefix_mask, self.tropd_config,
                         generator=self._trust_region_generator(student_logits.device))
        for key, value in out.stats.items():
            if value == value:
                self._metrics["train"][key].append(float(value))
        return (out.loss, None) if return_outputs else out.loss
