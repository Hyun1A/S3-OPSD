from __future__ import annotations

import torch

from opd.rewards import reward_correctness

from .opsd_trainer import OPSDTrainer


class SDPOTrainer(OPSDTrainer):
    def __init__(self, *args, num_generations: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        if num_generations < 2:
            raise ValueError("SDPO needs at least two rollouts per prompt")
        self.num_generations = num_generations
        self._sdpo_stats: dict[str, float] = {}

    def verify_rollouts(self, completion_texts, golds, inputs) -> list[float]:
        return reward_correctness(completion_texts, golds)

    def teacher_user_message(self, problem, solution, was_correct, inputs=None, index=None) -> str:
        parts = [f"Problem: {problem}\n"]
        if solution is not None:
            parts.append(f"Correct solution:\n{solution}\n")
        if not was_correct:
            parts.append("The following is feedback from your unsuccessful earlier attempt:\n"
                         "The final boxed answer was incorrect.\n")
        parts.append("Correctly solve the original question.\n"
                     "Please reason step by step, and put your final answer within \\boxed{}.")
        return "\n".join(parts)

    def build_teacher_prompts(self, inputs, generation_ids, completion_texts):
        tokenizer = self.processing_class
        problems, golds = inputs["problems"], inputs["gold_answers"]
        group, batch = self.num_generations, len(problems)
        if batch % group:
            raise ValueError("per_device_train_batch_size must be a multiple of num_generations")
        rewards = self.verify_rollouts(completion_texts, golds, inputs)

        prompts, with_solution = [], 0
        for start in range(0, batch, group):
            members = range(start, start + group)
            correct = [i for i in members if rewards[i] > 0]
            for i in members:
                donor = i if rewards[i] > 0 else (correct[0] if correct else None)
                solution = None
                if donor is not None:
                    solution = completion_texts[donor].strip()
                    if tokenizer.eos_token:
                        solution = solution.replace(tokenizer.eos_token, "").strip()
                    with_solution += 1
                message = self.teacher_user_message(problems[i], solution, rewards[i] > 0, inputs, i)
                prompts.append(tokenizer.apply_chat_template(
                    [{"role": "user", "content": message}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=self.teacher_thinking))

        side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            lengths = [len(ids) for ids in tokenizer(
                prompts, padding=False, truncation=True, max_length=self.args.max_length)["input_ids"]]
            encoded = tokenizer(prompts, padding="max_length", truncation=True,
                                max_length=max(lengths), return_tensors="pt")
        finally:
            tokenizer.padding_side = side

        device = generation_ids.device
        teacher_prompts = encoded["input_ids"].to(device)
        inputs["teacher_prompt_attention_mask"] = encoded["attention_mask"].to(device)
        inputs["teacher_prompt_length"] = teacher_prompts.shape[1]
        inputs["teacher_prompt_lengths_per_example"] = torch.tensor(lengths, device=device)
        self._sdpo_stats = {
            "sdpo/group_accuracy": float(sum(rewards) / max(1, len(rewards))),
            "sdpo/teacher_has_solution_frac": float(with_solution / max(1, batch)),
        }
        return teacher_prompts

    def log(self, logs, start_time=None):
        logs.update(self._sdpo_stats)
        super().log(logs, start_time)
