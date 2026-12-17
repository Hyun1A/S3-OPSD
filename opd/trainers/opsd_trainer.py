from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from accelerate.utils import is_peft_model
from torch.utils.data import SequentialSampler
from transformers.trainer_callback import TrainerCallback
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.utils import disable_dropout_in_model, ensure_master_addr_port
from vllm import LLM, SamplingParams

from opd.objectives.distillation_loss import distillation_loss

from .collator import SelfDistillationCollator


class EMAUpdateCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        if self.trainer.use_ema_teacher and self.trainer.accelerator.sync_gradients:
            self.trainer._update_ema()


class VLLMSyncCallback(TrainerCallback):

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        t = self.trainer
        if (state.global_step != t._last_vllm_sync_step
                and state.global_step % t.vllm_sync_frequency == 0
                and t.accelerator.sync_gradients):
            t._move_model_to_vllm()
            t._last_vllm_sync_step = state.global_step


class ResumeStateCallback(TrainerCallback):

    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        t = self.trainer
        if not state.global_step or t._resume_state_applied:
            return
        t._resume_state_applied = True
        if t.use_ema_teacher:
            t._restore_ema(t._resume_path)
        t._move_model_to_vllm()
        t._last_vllm_sync_step = state.global_step


class OPSDTrainer(SFTTrainer):
    _tag_names = ["trl", "opsd"]
    _name = "OPSD"

    def __init__(
        self,
        model,
        args,
        train_dataset,
        processing_class,
        peft_config=None,
        data_collator=None,
        fixed_teacher: bool = False,
        use_ema_teacher: bool = False,
        ema_decay: float = 0.999,
        student_thinking: bool = False,
        teacher_thinking: bool = True,
        teacher_prompt_style: str = "opsd",
        divergence: str = "forward_kl",
        divergence_token_chunk_size: int = 128,
        token_clip: float | None = None,
        save_generations_every: int = 5,
    ):
        self.model_name_or_path = model if isinstance(model, str) else model.config._name_or_path
        if data_collator is None:
            data_collator = SelfDistillationCollator(
                processing_class, max_length=args.max_length, student_thinking=student_thinking,
                teacher_thinking=teacher_thinking, teacher_prompt_style=teacher_prompt_style)
        super().__init__(model, args=args, data_collator=data_collator, train_dataset=train_dataset,
                         eval_dataset=None, processing_class=processing_class, peft_config=peft_config)
        if args.disable_dropout:
            disable_dropout_in_model(self.model)

        if fixed_teacher and peft_config is None:
            raise ValueError("fixed_teacher disables the LoRA adapter and therefore requires use_peft")
        if fixed_teacher and use_ema_teacher:
            raise ValueError("fixed_teacher and use_ema_teacher are mutually exclusive")
        if not args.use_vllm or args.vllm_mode != "colocate" or args.vllm_tensor_parallel_size != 1:
            raise ValueError("rollouts require --use_vllm --vllm_mode colocate --vllm_tensor_parallel_size 1")

        self.beta = args.beta
        self.temperature = args.temperature
        self.divergence = divergence
        self.divergence_token_chunk_size = divergence_token_chunk_size
        self.token_clip = token_clip
        self.fixed_teacher = fixed_teacher
        self.use_ema_teacher = use_ema_teacher
        self.ema_decay = ema_decay
        self.teacher_thinking = teacher_thinking
        self._ema_params = None
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._generations: list[dict] = []
        self.save_generations_every = int(save_generations_every)
        if self.use_ema_teacher:
            self.add_callback(EMAUpdateCallback(self))

        os.environ["RANK"] = str(self.accelerator.process_index)
        os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
        os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
        ensure_master_addr_port()
        kv_cache_gb = float(os.environ.get("VLLM_KV_CACHE_GB", "0") or 0)
        kv_cache = {"kv_cache_memory_bytes": int(kv_cache_gb * 2 ** 30)} if kv_cache_gb > 0 else {}
        self.vllm_engine = LLM(
            model=self.model_name_or_path,
            tensor_parallel_size=1,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            **kv_cache,
            max_num_seqs=args.per_device_train_batch_size * args.gradient_accumulation_steps,
            max_model_len=args.max_length,
            distributed_executor_backend="external_launcher",
            model_impl="vllm",
            seed=self.accelerator.process_index,
            enforce_eager=False,
        )
        self.accelerator.wait_for_everyone()
        self.vllm_sync_frequency = args.vllm_sync_frequency
        self._last_vllm_sync_step = -1
        self.add_callback(VLLMSyncCallback(self))

        self._resume_path = None
        self._resume_state_applied = False
        self.add_callback(ResumeStateCallback(self))

        self._phase_seconds = defaultdict(float)
        self._last_log_time = time.perf_counter()
        for name, key in (("_generate_on_policy_outputs_vllm", "generation"), ("compute_loss", "forward_loss"),
                          ("training_step", "training_step"), ("_move_model_to_vllm", "vllm_sync"),
                          ("_update_ema", "ema")):
            self._install_timer(name, key)

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        required = ["problem", "solution", "gold"]
        if self._signature_columns is None:
            self._signature_columns = required
        else:
            self._signature_columns += [c for c in required if c not in self._signature_columns]

    def _get_train_sampler(self, *args, **kwargs):
        return SequentialSampler(self.train_dataset)

    def _install_timer(self, name: str, key: str) -> None:
        fn = getattr(self, name)

        def timed(*a, **k):
            start = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self._phase_seconds[key] += time.perf_counter() - start

        setattr(self, name, timed)

    def _pop_phase_times(self) -> dict:
        now = time.perf_counter()
        out = {f"time/{k}": round(v, 2) for k, v in self._phase_seconds.items()}
        out["time/wall"] = round(now - self._last_log_time, 2)
        self._phase_seconds.clear()
        self._last_log_time = now
        return out

    def train(self, resume_from_checkpoint=None, *args, **kwargs):
        self._resume_path = resume_from_checkpoint if isinstance(resume_from_checkpoint, str) else None
        return super().train(resume_from_checkpoint, *args, **kwargs)

    def _save_checkpoint(self, model, trial, **kwargs):
        out = super()._save_checkpoint(model, trial, **kwargs)
        if self.use_ema_teacher and self._ema_params and self.args.should_save:
            path = Path(self.args.output_dir) / f"checkpoint-{int(self.state.global_step)}" / "ema_params.pt"
            tmp = path.with_suffix(".pt.tmp")
            torch.save({k: v.detach().cpu() for k, v in self._ema_params.items()}, tmp)
            os.replace(tmp, path)
        return out

    def _trainable_parameters(self) -> dict:
        model = self.accelerator.unwrap_model(self.model)
        return {n: p for n, p in model.named_parameters() if p.requires_grad}

    def _restore_ema(self, resume_path) -> None:
        path = Path(resume_path) / "ema_params.pt" if resume_path else None
        if path is None or not path.is_file():
            raise FileNotFoundError(f"cannot resume the EMA teacher: {path} is missing")
        loaded = torch.load(path, map_location="cpu")
        live = self._trainable_parameters()
        missing = sorted(set(live) - set(loaded))
        if missing:
            raise RuntimeError(f"EMA state at {path} lacks {len(missing)} trainable tensors")
        self._ema_params = {n: loaded[n].to(device=p.device, dtype=p.dtype) for n, p in live.items()}

    def _update_ema(self):
        live = self._trainable_parameters()
        if self._ema_params is None:
            self._ema_params = {n: p.data.clone().detach() for n, p in live.items()}
            return
        for name, param in live.items():
            ema = self._ema_params.get(name)
            if ema is None:
                continue
            if ema.device != param.data.device:
                ema = ema.to(param.data.device)
                self._ema_params[name] = ema
            ema.mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

    @contextmanager
    def _ema_teacher_context(self, model):
        if self._ema_params is None:
            yield
            return
        unwrapped = self.accelerator.unwrap_model(model)
        saved = {}
        for name, param in unwrapped.named_parameters():
            if not param.requires_grad or name not in self._ema_params:
                continue
            ema = self._ema_params[name]
            if ema.device != param.data.device:
                ema = ema.to(param.data.device)
                self._ema_params[name] = ema
            saved[name] = param.data
            param.data = ema
        try:
            yield
        finally:
            for name, param in unwrapped.named_parameters():
                if name in saved:
                    param.data = saved[name]

    def teacher_context(self, model):
        if self.use_ema_teacher:
            return self._ema_teacher_context(model)
        if self.fixed_teacher and is_peft_model(model):
            return self.accelerator.unwrap_model(model).disable_adapter()
        return nullcontext()

    def student_and_teacher_logits(self, model, inputs):
        s_len = inputs["student_prompt_length"]
        t_len = inputs["teacher_prompt_length"]
        student = model(input_ids=inputs["student_input_ids"],
                        attention_mask=inputs["student_attention_mask"])
        student_logits = student.logits[:, s_len - 1:-1, :]
        del student
        with torch.no_grad(), self.teacher_context(model):
            teacher = model(input_ids=inputs["teacher_input_ids"],
                            attention_mask=inputs["teacher_attention_mask"])
            teacher_logits = teacher.logits[:, t_len - 1:-1, :]
            del teacher
        return student_logits, teacher_logits, inputs["labels"][:, s_len:]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        student_logits, teacher_logits, labels = self.student_and_teacher_logits(model, inputs)
        loss = distillation_loss(
            student_logits, teacher_logits, labels, divergence=self.divergence, beta=self.beta,
            temperature=self.temperature, token_chunk_size=self.divergence_token_chunk_size,
            token_clip=self.token_clip)
        return (loss, None) if return_outputs else loss

    def sampling_params(self, **overrides) -> SamplingParams:
        top_k = self.args.top_k if self.args.top_k and self.args.top_k > 0 else -1
        params = dict(n=1, temperature=self.args.temperature, top_p=self.args.top_p, top_k=top_k,
                      max_tokens=self.args.max_completion_length)
        params.update(overrides)
        return SamplingParams(**params)

    def _generate_on_policy_outputs_vllm(self, inputs):
        tokenizer = self.processing_class
        device = self.accelerator.device
        max_new = self.args.max_completion_length
        pad_id = tokenizer.pad_token_id
        prompts = tokenizer.batch_decode(inputs["student_prompts"], skip_special_tokens=False)
        if tokenizer.pad_token:
            prompts = [p.replace(tokenizer.pad_token, "") for p in prompts]
        outputs = self.vllm_engine.generate(prompts, sampling_params=self.sampling_params(), use_tqdm=False)
        completion_ids = [list(o.token_ids)[:max_new] for out in outputs for o in out.outputs]

        prompt_ids = tokenizer(
            prompts, return_tensors="pt", padding="longest", truncation=True,
            max_length=max(1, self.args.max_length - max_new), add_special_tokens=False,
        ).input_ids.to(device)
        completion = torch.full((len(completion_ids), max_new), pad_id, dtype=torch.long, device=device)
        for i, ids in enumerate(completion_ids):
            completion[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        input_ids = torch.cat([prompt_ids, completion], dim=1)
        attention_mask = torch.ones_like(input_ids)
        attention_mask[input_ids == pad_id] = 0
        completion_texts = [tokenizer.decode(ids, skip_special_tokens=False) for ids in completion_ids]
        return input_ids, attention_mask, prompts, completion_texts

    def _move_model_to_vllm(self):
        engine_model = self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
        if is_peft_model(self.model):
            self.model.merge_adapter()
            for name, param in self.model.named_parameters():
                name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                if self.model.prefix in name or "original_module" in name:
                    continue
                engine_model.load_weights([(name.replace("modules_to_save.default.", ""), param.data)])
            self.model.unmerge_adapter()
        else:
            for name, param in self.model.named_parameters():
                engine_model.load_weights([(name, param.data)])
        self.vllm_engine.reset_prefix_cache()

    def build_teacher_prompts(self, inputs, generation_ids, completion_texts):
        return inputs["teacher_prompts"]

    def training_step(self, model, inputs, num_items_in_batch=None):
        generated_ids, generated_mask, prompt_texts, completion_texts = \
            self._generate_on_policy_outputs_vllm(inputs)
        s_len = inputs["student_prompt_length"]
        pad_id = self.processing_class.pad_token_id
        generation_ids = generated_ids[:, s_len:]
        inputs["student_input_ids"] = generated_ids
        inputs["student_attention_mask"] = generated_mask

        teacher_prompts = self.build_teacher_prompts(inputs, generation_ids, completion_texts)
        inputs["teacher_prompts"] = teacher_prompts
        teacher_ids = torch.cat([teacher_prompts, generation_ids], dim=1)
        teacher_mask = torch.ones_like(teacher_ids)
        teacher_mask[teacher_ids == pad_id] = 0
        inputs["teacher_input_ids"] = teacher_ids
        inputs["teacher_attention_mask"] = teacher_mask

        labels = generated_ids.clone()
        for i in range(labels.shape[0]):
            labels[i, :int(inputs["student_prompt_lengths_per_example"][i])] = -100
        labels[labels == pad_id] = -100
        inputs["labels"] = labels

        if self.accelerator.is_main_process and self.save_generations_every > 0:
            self._generations.extend({"step": self.state.global_step, "prompt": p, "completion": c}
                                     for p, c in zip(prompt_texts, completion_texts))
        loss = super().training_step(model, inputs, num_items_in_batch)
        step = self.state.global_step
        if (self._generations and step > 0 and self.accelerator.sync_gradients
                and step % self.save_generations_every == 0):
            self._save_generations(step)
        return loss

    def _save_generations(self, step: int) -> None:
        out = Path(self.args.output_dir) / "generations"
        out.mkdir(parents=True, exist_ok=True)
        payload = {"step": step, "num_samples": len(self._generations), "generations": self._generations}
        (out / f"generations_step_{step}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        self._generations = []

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {k: sum(v) / len(v) for k, v in self._metrics[mode].items() if v}
        if mode == "train":
            logs.update(self._pop_phase_times())
        else:
            metrics = {f"eval_{k}": v for k, v in metrics.items()}
        super().log({**logs, **metrics}, start_time)
        self._metrics[mode].clear()
