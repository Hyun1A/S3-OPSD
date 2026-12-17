from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import transformers
from datasets import Dataset
from transformers import AutoConfig, AutoTokenizer, set_seed
from trl import ModelConfig, TrlParser, get_peft_config
from trl.experimental.gold import GOLDConfig

from opd.data.schedule import load_schedule
from opd.memory import apply_memory_budget

METHODS = ("opsd", "sdft", "sdpo", "tip", "tropd")
GEMMA4_LORA_TARGETS = (r"model\.language_model\.layers\.\d+\."
                       r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))")
PROMPTS_PER_STEP = 32


@dataclass
class DistillationArguments:
    method: str = field(default="opsd", metadata={"choices": METHODS})
    schedule: str = field(default="data/math/train_schedule.jsonl")
    divergence: str = field(default="forward_kl", metadata={"choices": ["jsd", "forward_kl", "reverse_kl"]})
    fixed_teacher: bool = field(default=False, metadata={"help": "teacher = initial policy (adapter disabled)"})
    use_ema_teacher: bool = field(default=False, metadata={"help": "teacher = EMA of the student"})
    ema_decay: float = field(default=0.99, metadata={"help": "1 - EMA update rate"})
    teacher_prompt_style: str = field(default="opsd", metadata={"choices": ["opsd", "sdft"]})
    token_clip: float = field(default=0.0, metadata={"help": "per-vocabulary-entry cap; 0 disables it"})
    divergence_token_chunk_size: int = field(default=128)
    student_thinking: bool = field(default=False)
    teacher_thinking: bool = field(default=True)
    sdpo_rollouts: int = field(default=4)
    tip_retention_ratio: float = field(default=0.5)
    tip_entropy_clip_quantile: float = field(default=0.98)
    tip_div_clip_quantile: float = field(default=1.0)
    tropd_beta: float = field(default=0.001)
    tropd_topk: int = field(default=64)
    tropd_trust_estimator: str = field(default="k1", metadata={"choices": ["k1", "full"]})
    tropd_prefix_source: str = field(default="reference_solution",
                                     metadata={"choices": ["reference_solution", "teacher_rollouts"]})
    tropd_teacher_rollouts: str = field(default="")
    tropd_prefix_horizon: int = field(default=0, metadata={"help": "0 = max_steps"})
    tropd_max_prefix_tokens: int = field(default=0, metadata={"help": "0 = max_completion_length"})


def model_init_kwargs(model_args: ModelConfig, gradient_checkpointing: bool) -> tuple[dict, object]:
    config = AutoConfig.from_pretrained(model_args.model_name_or_path)
    if gradient_checkpointing:
        config.use_cache = False
        if hasattr(config, "text_config"):
            config.text_config.use_cache = False
    kwargs = {"attn_implementation": model_args.attn_implementation or "flash_attention_2", "config": config}
    dtype_key = "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
    dtype = model_args.dtype or "bfloat16"
    kwargs[dtype_key] = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    return kwargs, config


def peft_config_for(model_args: ModelConfig, config):
    peft_config = get_peft_config(model_args)
    if peft_config is not None and getattr(config, "model_type", None) == "gemma4":
        peft_config.target_modules = GEMMA4_LORA_TARGETS
    return peft_config


def latest_checkpoint(output_dir: str) -> str | None:
    ckpts = sorted((p for p in Path(output_dir).glob("checkpoint-*") if (p / "trainer_state.json").is_file()),
                   key=lambda p: int(p.name.split("-")[-1]))
    return str(ckpts[-1]) if ckpts else None


def build_trainer(script_args, training_args, model_args):
    world = int(os.environ.get("WORLD_SIZE", 1))
    completions = training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * world
    if completions != PROMPTS_PER_STEP:
        raise ValueError(f"each optimizer step must cover {PROMPTS_PER_STEP} rollouts, got {completions}")
    group = script_args.sdpo_rollouts if script_args.method == "sdpo" else 1
    if training_args.per_device_train_batch_size % group:
        raise ValueError("per_device_train_batch_size must be a multiple of sdpo_rollouts")

    init_kwargs, config = model_init_kwargs(model_args, training_args.gradient_checkpointing)
    training_args.model_init_kwargs = init_kwargs
    training_args.dataset_kwargs = {**(training_args.dataset_kwargs or {}), "skip_prepare_dataset": True}
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = load_schedule(script_args.schedule, int(training_args.max_steps) * completions // group)
    records = []
    for row in rows:
        record = {"problem": row["question"], "solution": row["reference_solution"],
                  "pid": int(row["pid"]), "schedule_index": int(row["schedule_index"])}
        if script_args.method == "sdpo":
            record["gold"] = str(row["gold"])
        records.extend([record] * group)

    common = dict(
        model=model_args.model_name_or_path, args=training_args, train_dataset=Dataset.from_list(records),
        processing_class=tokenizer, peft_config=peft_config_for(model_args, config),
        fixed_teacher=script_args.fixed_teacher, use_ema_teacher=script_args.use_ema_teacher,
        ema_decay=script_args.ema_decay, student_thinking=script_args.student_thinking,
        teacher_thinking=script_args.teacher_thinking, teacher_prompt_style=script_args.teacher_prompt_style,
        divergence=script_args.divergence, divergence_token_chunk_size=script_args.divergence_token_chunk_size,
        token_clip=script_args.token_clip or None,
    )
    if script_args.method == "sdpo":
        from opd.trainers.sdpo_trainer import SDPOTrainer
        return SDPOTrainer(**common, num_generations=script_args.sdpo_rollouts)
    if script_args.method == "tip":
        from opd.trainers.tip_trainer import TIPTrainer
        return TIPTrainer(**common, tip_retention_ratio=script_args.tip_retention_ratio,
                          tip_entropy_clip_quantile=script_args.tip_entropy_clip_quantile,
                          tip_div_clip_quantile=script_args.tip_div_clip_quantile)
    if script_args.method == "tropd":
        from opd.trainers.tropd_trainer import TrOPDTrainer
        return TrOPDTrainer(**common, tropd_beta=script_args.tropd_beta, tropd_topk=script_args.tropd_topk,
                            tropd_trust_estimator=script_args.tropd_trust_estimator,
                            tropd_prefix_source=script_args.tropd_prefix_source,
                            tropd_teacher_rollouts=script_args.tropd_teacher_rollouts,
                            tropd_prefix_horizon=script_args.tropd_prefix_horizon,
                            tropd_max_prefix_tokens=script_args.tropd_max_prefix_tokens)
    from opd.trainers.opsd_trainer import OPSDTrainer
    return OPSDTrainer(**common)


def main() -> None:
    parser = TrlParser((DistillationArguments, GOLDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    apply_memory_budget()
    set_seed(training_args.seed)
    trainer = build_trainer(script_args, training_args, model_args)
    if trainer.accelerator.is_main_process:
        Path(training_args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(training_args.output_dir) / "run_config.json").write_text(
            json.dumps({"script": asdict(script_args), "model": model_args.model_name_or_path}, indent=2))
    trainer.train(resume_from_checkpoint=latest_checkpoint(training_args.output_dir))
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main()
