from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from transformers import AutoConfig, AutoTokenizer, TrainingArguments, set_seed
from trl.experimental.gold import GOLDConfig

from opd.data.schedule import load_schedule
from opd.memory import apply_memory_budget
from opd.train_distill import latest_checkpoint

from .trainers import (MultiTaskCollator, MultiTaskSDPOTrainer, SupervisedCollator, SupervisedTrainer,
                       freeze_output_head, install_fixed_teacher, install_reference)

PROMPTS_PER_STEP = 32
DISTILLATION_METHODS = ("opsd", "sdft", "sdpo", "tip", "tropd", "s3opsd")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data/multitask/train/mixture.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--per-device-batch", type=int, default=0,
                        help="overrides per_device_train_batch_size of the config (default 32 / world size)")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def model_init_kwargs(cfg: dict, model_path: str) -> dict:
    config = AutoConfig.from_pretrained(model_path)
    config.use_cache = False
    return {"attn_implementation": cfg["attn_implementation"], "config": config, "dtype": torch.bfloat16}


def dataset_from(rows: list[dict], group: int, with_record: bool) -> Dataset:
    out = []
    for r in rows:
        row = {"problem": r["question"], "solution": r["reference_solution"], "pid": int(r["pid"]),
               "schedule_index": int(r["schedule_index"]), "domain": r["domain"]}
        if with_record:
            row["gold"] = str(r.get("gold", ""))
            row["record"] = json.dumps(r["record"], ensure_ascii=False)
        out.extend([row] * group)
    return Dataset.from_list(out)


def common_training_arguments(cfg: dict, args, per_device: int, accum: int) -> dict:
    return dict(
        output_dir=args.output, max_steps=args.steps, per_device_train_batch_size=per_device,
        gradient_accumulation_steps=accum, gradient_checkpointing=cfg["gradient_checkpointing"],
        learning_rate=cfg["learning_rate"], optim=cfg["optim"], max_grad_norm=cfg["max_grad_norm"],
        lr_scheduler_type=cfg["lr_scheduler_type"], warmup_steps=cfg["warmup_steps"],
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.steps // args.save_steps + 1,
        logging_steps=1, eval_strategy="no", report_to=[], bf16=True, seed=args.seed, data_seed=args.seed,
    )


def train_sft(cfg: dict, args, rows, per_device: int, accum: int) -> None:
    from transformers import AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_init_kwargs(cfg, args.model))
    trainer = SupervisedTrainer(
        model=model, args=TrainingArguments(**common_training_arguments(cfg, args, per_device, accum),
                                            remove_unused_columns=False),
        train_dataset=dataset_from(rows, 1, False), processing_class=tokenizer,
        data_collator=SupervisedCollator(tokenizer, cfg["max_length"], cfg["max_completion_length"]))
    trainer.train(resume_from_checkpoint=latest_checkpoint(args.output))
    trainer.save_model(args.output)


def train_distillation(cfg: dict, args, rows, per_device: int, accum: int) -> None:
    method = cfg["method"]
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    training_args = GOLDConfig(
        **common_training_arguments(cfg, args, per_device, accum),
        beta=cfg["beta"], lmbda=1.0, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
        max_completion_length=cfg["max_completion_length"], max_length=cfg["max_length"],
        use_vllm=True, vllm_mode="colocate", vllm_tensor_parallel_size=1,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
    )
    training_args.model_init_kwargs = model_init_kwargs(cfg, args.model)
    training_args.dataset_kwargs = {"skip_prepare_dataset": True}
    if method == "sdpo":
        training_args.remove_unused_columns = False

    fixed_by_snapshot = cfg["fixed_teacher"]
    collator = MultiTaskCollator(tokenizer, max_length=cfg["max_length"], student_thinking=False,
                                 teacher_thinking=True, teacher_prompt_style=cfg["teacher_prompt_style"])
    group = cfg.get("sdpo_rollouts", 1) if method == "sdpo" else 1
    shared = dict(
        model=args.model, args=training_args, train_dataset=dataset_from(rows, group, method == "sdpo"),
        processing_class=tokenizer, peft_config=None, data_collator=collator,
        fixed_teacher=False, use_ema_teacher=cfg["use_ema_teacher"] or fixed_by_snapshot,
        ema_decay=1.0 if fixed_by_snapshot else cfg["ema_decay"], student_thinking=False, teacher_thinking=True,
        teacher_prompt_style=cfg["teacher_prompt_style"], divergence=cfg["divergence"],
        divergence_token_chunk_size=cfg["divergence_token_chunk_size"], token_clip=cfg["token_clip"] or None,
    )
    if method == "s3opsd":
        from s3opsd.trainer import S3OPSDTrainer
        trainer = S3OPSDTrainer(**shared, block_size=cfg["block_size"], teacher_mix_beta=cfg["teacher_mix_beta"],
                                score_chunk=cfg["score_chunk"])
        freeze_output_head(trainer)
        install_reference(trainer, args.model)
    elif method == "sdpo":
        trainer = MultiTaskSDPOTrainer(**shared, num_generations=cfg["sdpo_rollouts"])
    elif method == "tip":
        from opd.trainers.tip_trainer import TIPTrainer
        trainer = TIPTrainer(**shared, tip_retention_ratio=cfg["tip_retention_ratio"],
                             tip_entropy_clip_quantile=cfg["tip_entropy_clip_quantile"],
                             tip_div_clip_quantile=cfg["tip_div_clip_quantile"])
    elif method == "tropd":
        from opd.trainers.tropd_trainer import TrOPDTrainer
        shared.pop("data_collator")
        trainer = TrOPDTrainer(**shared, tropd_beta=cfg["tropd_beta"], tropd_topk=cfg["tropd_topk"],
                               tropd_trust_estimator=cfg["tropd_trust_estimator"],
                               tropd_prefix_source=cfg["tropd_prefix_source"], tropd_base_collator=collator)
    else:
        from opd.trainers.opsd_trainer import OPSDTrainer
        trainer = OPSDTrainer(**shared)
    if fixed_by_snapshot:
        install_fixed_teacher(trainer, args.model)

    trainer.train(resume_from_checkpoint=latest_checkpoint(args.output))
    trainer.save_model(args.output)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if cfg["method"] not in (*DISTILLATION_METHODS, "sft"):
        raise ValueError(f"unknown method {cfg['method']!r}")
    apply_memory_budget()
    set_seed(args.seed)
    world = int(os.environ.get("WORLD_SIZE", 1))
    per_device = args.per_device_batch or cfg.get("per_device_train_batch_size") or PROMPTS_PER_STEP // world
    accum = PROMPTS_PER_STEP // (per_device * world)
    if per_device * accum * world != PROMPTS_PER_STEP:
        raise ValueError(f"{per_device} x {accum} x {world} does not give {PROMPTS_PER_STEP} rollouts per step")
    group = cfg.get("sdpo_rollouts", 1) if cfg["method"] == "sdpo" else 1
    rows = load_schedule(args.data, args.steps * PROMPTS_PER_STEP // group)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    (Path(args.output) / "run_config.json").write_text(json.dumps({**cfg, "model": args.model}, indent=2))
    if cfg["method"] == "sft":
        train_sft(cfg, args, rows, per_device, accum)
    else:
        train_distillation(cfg, args, rows, per_device, accum)


if __name__ == "__main__":
    main()
