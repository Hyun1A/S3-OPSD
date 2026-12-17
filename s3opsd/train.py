from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer, set_seed
from trl import ModelConfig, TrlParser
from trl.experimental.gold import GOLDConfig

from opd.data.schedule import load_schedule
from opd.memory import apply_memory_budget
from opd.train_distill import PROMPTS_PER_STEP, latest_checkpoint, model_init_kwargs, peft_config_for

from .trainer import S3OPSDTrainer


@dataclass
class S3OPSDArguments:
    schedule: str = field(default="data/math/train_schedule.jsonl")
    block_size: int = field(default=256, metadata={"help": "one supervised token per block of this many tokens"})
    teacher_mix_beta: float = field(default=0.15, metadata={"help": "weight of the initial policy in q*"})
    token_clip: float = field(default=0.05, metadata={"help": "per-vocabulary-entry cap; 0 disables it"})
    ema_decay: float = field(default=0.9995, metadata={"help": "1 - EMA update rate of the teacher"})
    teacher_prompt_style: str = field(default="sdft", metadata={"choices": ["opsd", "sdft"]})
    score_chunk: int = field(default=1024, metadata={"help": "positions per LM-head chunk when scoring"})
    student_thinking: bool = field(default=False)
    teacher_thinking: bool = field(default=True)


def main() -> None:
    parser = TrlParser((S3OPSDArguments, GOLDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    apply_memory_budget()
    set_seed(training_args.seed)
    world = int(os.environ.get("WORLD_SIZE", 1))
    completions = training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * world
    if completions != PROMPTS_PER_STEP:
        raise ValueError(f"each optimizer step must cover {PROMPTS_PER_STEP} rollouts, got {completions}")

    init_kwargs, config = model_init_kwargs(model_args, training_args.gradient_checkpointing)
    training_args.model_init_kwargs = init_kwargs
    training_args.dataset_kwargs = {**(training_args.dataset_kwargs or {}), "skip_prepare_dataset": True}
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = load_schedule(script_args.schedule, int(training_args.max_steps) * completions)
    dataset = Dataset.from_list([{"problem": r["question"], "solution": r["reference_solution"],
                                  "pid": int(r["pid"]), "schedule_index": int(r["schedule_index"])}
                                 for r in rows])

    trainer = S3OPSDTrainer(
        model=model_args.model_name_or_path, args=training_args, train_dataset=dataset,
        processing_class=tokenizer, peft_config=peft_config_for(model_args, config),
        use_ema_teacher=True, ema_decay=script_args.ema_decay,
        student_thinking=script_args.student_thinking, teacher_thinking=script_args.teacher_thinking,
        teacher_prompt_style=script_args.teacher_prompt_style, divergence="forward_kl",
        token_clip=script_args.token_clip or None, block_size=script_args.block_size,
        teacher_mix_beta=script_args.teacher_mix_beta, score_chunk=script_args.score_chunk,
    )
    if trainer.accelerator.is_main_process:
        Path(training_args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(training_args.output_dir) / "run_config.json").write_text(
            json.dumps({"script": asdict(script_args), "model": model_args.model_name_or_path}, indent=2))
    trainer.train(resume_from_checkpoint=latest_checkpoint(training_args.output_dir))
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main()
