from __future__ import annotations

import torch

TEACHER_PROMPT_STYLES = ("opsd", "sdft")

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

REDERIVE_PROMPT = (
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n"
)


def student_math_message(problem: str) -> str:
    return f"Problem: {problem}\n\n{MATH_INSTRUCTION}"


def teacher_math_message(problem: str, solution: str, style: str) -> str:
    if style == "sdft":
        return (
            f"Problem: {problem}\n\n"
            f"This is an example for a response to the question:\n"
            f"{solution}\n\n"
            f"Now answer with a response of your own, including the thinking process:\n"
            f"{MATH_INSTRUCTION}"
        )
    return (
        f"Problem: {problem}\n\n"
        f"Here is a reference solution to this problem:\n"
        f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
        f"{REDERIVE_PROMPT}\n"
        f"{MATH_INSTRUCTION}"
    )


class SelfDistillationCollator:

    def __init__(self, tokenizer, max_length: int = 20000, student_thinking: bool = False,
                 teacher_thinking: bool = True, teacher_prompt_style: str = "opsd"):
        if teacher_prompt_style not in TEACHER_PROMPT_STYLES:
            raise ValueError(f"unknown teacher_prompt_style {teacher_prompt_style!r}")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.student_thinking = student_thinking
        self.teacher_thinking = teacher_thinking
        self.teacher_prompt_style = teacher_prompt_style
        self.tokenizer.padding_side = "right"

    def messages(self, feature: dict) -> tuple[str, str]:
        return (student_math_message(feature["problem"]),
                teacher_math_message(feature["problem"], feature["solution"], self.teacher_prompt_style))

    def _encode(self, prompts: list[str]) -> tuple[dict, list[int], int]:
        lengths = [len(ids) for ids in self.tokenizer(
            prompts, padding=False, truncation=True, max_length=self.max_length)["input_ids"]]
        width = max(lengths)
        encoded = self.tokenizer(prompts, padding="max_length", truncation=True,
                                 max_length=width, return_tensors="pt")
        return encoded, lengths, width

    def __call__(self, features):
        student_prompts, teacher_prompts = [], []
        for feature in features:
            student, teacher = self.messages(feature)
            student_prompts.append(self.tokenizer.apply_chat_template(
                [{"role": "user", "content": student}], tokenize=False,
                add_generation_prompt=True, enable_thinking=self.student_thinking))
            teacher_prompts.append(self.tokenizer.apply_chat_template(
                [{"role": "user", "content": teacher}], tokenize=False,
                add_generation_prompt=True, enable_thinking=self.teacher_thinking))

        student, student_lengths, student_width = self._encode(student_prompts)
        teacher, teacher_lengths, teacher_width = self._encode(teacher_prompts)
        batch = {
            "student_prompts": student["input_ids"],
            "student_prompt_attention_mask": student["attention_mask"],
            "student_prompt_length": student_width,
            "student_prompt_lengths_per_example": torch.tensor(student_lengths),
            "teacher_prompts": teacher["input_ids"],
            "teacher_prompt_attention_mask": teacher["attention_mask"],
            "teacher_prompt_length": teacher_width,
            "teacher_prompt_lengths_per_example": torch.tensor(teacher_lengths),
        }
        if all("gold" in f for f in features):
            batch["problems"] = [f["problem"] for f in features]
            batch["gold_answers"] = [str(f["gold"]) for f in features]
        return batch
