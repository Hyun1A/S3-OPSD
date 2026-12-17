from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from accelerate.utils import is_peft_model

from opd.objectives.divergences import divergence_from_logits
from opd.trainers.opsd_trainer import OPSDTrainer

from .packing import pack_rows, split_rows
from .selection import block_argmax_positions, importance_scores_from_logits


class S3OPSDTrainer(OPSDTrainer):
    _tag_names = ["trl", "s3opsd"]
    _name = "S3-OPSD"

    def __init__(self, *args, block_size: int = 256, teacher_mix_beta: float = 0.15,
                 score_chunk: int = 1024, **kwargs):
        super().__init__(*args, **kwargs)
        if block_size <= 0 or not 0.0 <= teacher_mix_beta < 1.0:
            raise ValueError("block_size must be positive and teacher_mix_beta in [0, 1)")
        self.block_size = int(block_size)
        self.teacher_mix_beta = float(teacher_mix_beta)
        self.score_chunk = int(score_chunk)
        self.reference_snapshot = None
        self._verified = False
        self._softcap = None

    def reference_context(self, model):
        return self.accelerator.unwrap_model(model).disable_adapter()

    def _lm_head(self, model):
        return self.accelerator.unwrap_model(model).get_output_embeddings()

    def _apply_head(self, model, hidden: torch.Tensor) -> torch.Tensor:
        head = self._lm_head(model)
        logits = head(hidden.to(next(head.parameters()).dtype))
        if self._softcap is None:
            config = self.accelerator.unwrap_model(model).config
            config = config.get_text_config() if hasattr(config, "get_text_config") else config
            self._softcap = getattr(config, "final_logit_softcapping", None) or 0.0
        return torch.tanh(logits / self._softcap) * self._softcap if self._softcap else logits

    def _final_norm(self, model):
        unwrapped = self.accelerator.unwrap_model(model)
        base = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
        decoder = base.get_decoder() if hasattr(base, "get_decoder") else getattr(base, "model", base)
        return decoder.norm

    def _verify_setup(self, model) -> None:
        head = self._lm_head(model)
        if any(p.requires_grad or "lora" in n.lower() for n, p in head.named_parameters()):
            raise RuntimeError("the LM head must be frozen and adapter-free")
        unwrapped = self.accelerator.unwrap_model(model)
        trainable = [n for n, p in unwrapped.named_parameters() if p.requires_grad]
        if self.reference_snapshot is None:
            if not is_peft_model(unwrapped) or any("lora" not in n.lower() for n in trainable):
                raise RuntimeError("with LoRA only adapter weights may be trainable")
        elif any(n not in self.reference_snapshot for n in trainable):
            raise RuntimeError("the initial-policy snapshot must cover every trainable tensor")

    def _check_head_path(self, model, hidden: torch.Tensor, reference: torch.Tensor) -> None:
        got = self._apply_head(model, hidden).float()
        err = (got - reference).abs().max() / reference.abs().max().clamp(min=1e-6)
        cos = F.cosine_similarity(got, reference, dim=0)
        if not torch.isfinite(err) or float(err) > 0.05 or float(cos) < 0.999:
            raise RuntimeError(f"head(final hidden state) does not reproduce the model logits "
                               f"(relative error {float(err):.3g}, cosine {float(cos):.6f})")

    def _hidden_rows(self, model, ids, mask, per_row, prompt_len, context, probe=False):
        captured = {}
        handle = self._final_norm(model).register_forward_hook(
            lambda _m, _a, output: captured.__setitem__("h", output.detach()))
        packed = pack_rows(ids, mask, per_row, prompt_len)
        try:
            with torch.no_grad(), context:
                if packed is not None:
                    out = model(input_ids=packed.input_ids, position_ids=packed.position_ids,
                                logits_to_keep=packed.keep[:1] if probe else 1)
                    hidden = captured.pop("h")[0]
                    if probe:
                        self._check_head_path(model, hidden[packed.keep[0]], out.logits[0, 0].float())
                    return split_rows(hidden.index_select(0, packed.keep), packed.sizes)
                keep = torch.tensor([prompt_len - 1], device=ids.device) if probe else 1
                out = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep)
                hidden = captured.pop("h")
                if probe:
                    self._check_head_path(model, hidden[0, prompt_len - 1], out.logits[0, 0].float())
                return [hidden[i, prompt_len - 1:prompt_len - 1 + len(ks)] if ks else None
                        for i, ks in enumerate(per_row)]
        finally:
            handle.remove()

    def _mixed_teacher(self, teacher_logits: torch.Tensor, reference_logits: torch.Tensor | None):
        if not self.teacher_mix_beta:
            return teacher_logits
        b = self.teacher_mix_beta
        return (1.0 - b) * teacher_logits.float() + b * reference_logits.detach().float()

    def _score(self, model, inputs, s_len, t_len, completion_lengths):
        probe = not self._verified
        if probe:
            self._verify_setup(model)
        teacher_mask = inputs["teacher_attention_mask"][:, t_len:]
        n_pos = [min(int(c), int(teacher_mask[i].sum())) for i, c in enumerate(completion_lengths)]
        positions = [list(range(n)) for n in n_pos]
        h_s = self._hidden_rows(model, inputs["student_input_ids"], inputs["student_attention_mask"],
                                positions, s_len, nullcontext(), probe=probe)
        h_t = self._hidden_rows(model, inputs["teacher_input_ids"], inputs["teacher_attention_mask"],
                                positions, t_len, self.teacher_context(model))
        h_r = None
        if self.teacher_mix_beta:
            h_r = self._hidden_rows(model, inputs["student_input_ids"], inputs["student_attention_mask"],
                                    positions, s_len, self.reference_context(model))
        self._verified = True

        live = [i for i, n in enumerate(n_pos) if n and h_s[i] is not None and h_t[i] is not None]
        scores = [[] for _ in n_pos]
        if not live:
            return scores, h_t, h_r
        hs = torch.cat([h_s[i] for i in live])
        ht = torch.cat([h_t[i] for i in live])
        hr = torch.cat([h_r[i] for i in live]) if h_r is not None else None
        del h_s
        chunks = []
        with torch.no_grad():
            for a in range(0, hs.shape[0], max(1, self.score_chunk)):
                b = min(a + self.score_chunk, hs.shape[0])
                m = b - a
                if hr is None:
                    logits = self._apply_head(model, torch.cat([hs[a:b], ht[a:b]]))
                    teacher = logits[m:]
                else:
                    logits = self._apply_head(model, torch.cat([hs[a:b], ht[a:b], hr[a:b]]))
                    teacher = self._mixed_teacher(logits[m:2 * m], logits[2 * m:])
                chunks.append(importance_scores_from_logits(logits[:m], teacher, self.temperature))
                del logits, teacher
            flat = torch.cat(chunks).cpu().tolist()
        offset = 0
        for i in live:
            scores[i] = flat[offset:offset + n_pos[i]]
            offset += n_pos[i]
        return scores, h_t, h_r

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        s_len = int(inputs["student_prompt_length"])
        t_len = int(inputs["teacher_prompt_length"])
        labels = inputs["labels"][:, s_len:]
        device = labels.device
        completion_lengths = [int((labels[i] != -100).sum()) for i in range(labels.shape[0])]

        scores, h_t, h_r = self._score(model, inputs, s_len, t_len, completion_lengths)
        selected = [block_argmax_positions(s, self.block_size) for s in scores]
        with torch.no_grad():
            teacher_rows = [self._apply_head(model, h_t[i].index_select(0, torch.tensor(ks, device=device))).detach()
                            if ks else None for i, ks in enumerate(selected)]
            reference_rows = [self._apply_head(model, h_r[i].index_select(0, torch.tensor(ks, device=device))).detach()
                              if ks and h_r is not None else None for i, ks in enumerate(selected)]
        del h_t, h_r

        union = sorted({k for ks in selected for k in ks})
        if not union:
            out = model(input_ids=inputs["student_input_ids"], attention_mask=inputs["student_attention_mask"],
                        logits_to_keep=torch.tensor([s_len - 1], device=device))
            loss = out.logits.float().sum() * 0.0
            return (loss, None) if return_outputs else loss

        index_in_union = {k: j for j, k in enumerate(union)}
        keep = torch.tensor(union, device=device, dtype=torch.long) + (s_len - 1)
        student_logits = model(input_ids=inputs["student_input_ids"],
                               attention_mask=inputs["student_attention_mask"], logits_to_keep=keep).logits

        row_losses = []
        for i, ks in enumerate(selected):
            if not ks:
                row_losses.append(student_logits.new_zeros(()))
                continue
            rows = torch.tensor([index_in_union[k] for k in ks], device=device)
            student = student_logits[i].index_select(0, rows)
            with torch.no_grad():
                teacher = self._mixed_teacher(teacher_rows[i], reference_rows[i])
            kl = divergence_from_logits(student, teacher, kind=self.divergence, beta=self.beta,
                                        temperature=self.temperature, pointwise_clip=self.token_clip)
            row_losses.append(kl.mean())
        n_selected = sum(len(ks) for ks in selected)
        loss = torch.stack([l * len(ks) for l, ks in zip(row_losses, selected)]).sum() / max(n_selected, 1)

        n_scored = sum(len(s) for s in scores)
        if n_scored:
            metrics = self._metrics["train"]
            metrics["s3opsd/S_mean"].append(sum(sum(s) for s in scores) / n_scored)
            metrics["s3opsd/S_selected_mean"].append(
                sum(scores[i][k] for i, ks in enumerate(selected) for k in ks) / max(n_selected, 1))
            metrics["s3opsd/selected_fraction"].append(n_selected / n_scored)
        return (loss, None) if return_outputs else loss
