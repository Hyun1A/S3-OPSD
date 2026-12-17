from __future__ import annotations

import os
from dataclasses import dataclass, field

from datasets import Dataset
from transformers import AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer, ModelConfig, TrlParser

from opd.data.schedule import load_schedule
from opd.memory import apply_memory_budget
from opd.rewards import reward_correctness
from opd.train_distill import latest_checkpoint, model_init_kwargs, peft_config_for


@dataclass
class GRPOArguments:
    schedule: str = field(default="data/math/train_schedule.jsonl")


def main() -> None:
    parser = TrlParser((GRPOArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    apply_memory_budget()
    set_seed(training_args.seed)
    if training_args.shuffle_dataset:
        raise ValueError("the schedule fixes the order; use --shuffle_dataset false")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    completions = (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
                   * world)
    if completions % training_args.num_generations:
        raise ValueError("completions per step must be divisible by num_generations")
    prompts_per_step = completions // training_args.num_generations

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def build(row: dict) -> dict:
        content = (f"Problem: {row['question']}\n"
                   "Please reason step by step, and put your final answer within \\boxed{}.")
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                               add_generation_prompt=True)
        return {"prompt": prompt, "Answer": str(row["gold"]), "pid": int(row["pid"]),
                "schedule_index": int(row["schedule_index"])}

    rows = load_schedule(script_args.schedule, int(training_args.max_steps) * prompts_per_step)
    init_kwargs, config = model_init_kwargs(model_args, gradient_checkpointing=False)
    init_kwargs.pop("config")
    training_args.model_init_kwargs = init_kwargs
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_correctness,
        args=training_args,
        train_dataset=Dataset.from_list([build(r) for r in rows]),
        processing_class=tokenizer,
        peft_config=peft_config_for(model_args, config),
    )
    trainer.train(resume_from_checkpoint=latest_checkpoint(training_args.output_dir))
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main()
