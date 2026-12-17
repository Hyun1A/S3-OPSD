from __future__ import annotations

from dataclasses import dataclass

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
MCQ_INSTRUCTION = (
    "Think briefly, then answer. Keep your reasoning under 200 words and finish "
    "with the letter of the correct option on its own last line, formatted "
    "exactly as: Answer: X"
)
NUMERIC_INSTRUCTION = (
    "Please reason step by step, then give the final numeric answer on the last "
    "line after 'Final Answer:'. Give a bare number with no units or symbols."
)
CODE_INSTRUCTION = (
    "Please reason step by step, then give the complete solution as a single "
    "Python code block fenced with ```python ... ```."
)
REDERIVE_PROMPT = (
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n"
)

TRAINING_TASKS = ("tooluse", "science", "medical", "math", "coding", "finance", "commonsense")


def teacher_message(problem: str, solution: str, style: str) -> str:
    if style == "sdft":
        return (f"{problem}\n\nThis is an example for a response to the question:\n{solution}\n\n"
                f"Now answer with a response of your own, including the thinking process:")
    if style == "opsd":
        return (f"{problem}\n\nHere is a reference solution to this problem:\n"
                f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
                f"{REDERIVE_PROMPT}")
    raise ValueError(f"unknown teacher prompt style {style!r}")


@dataclass(frozen=True)
class Benchmark:
    name: str
    split: str
    manifest: str
    answer_kind: str
    max_new_tokens: int
    prefix: str = ""
    suffix: str = ""
    limit: int = 300

    def user_message(self, question: str) -> str:
        return f"{self.prefix}{question}{self.suffix}"


SEEN = tuple(Benchmark(task, "seen", f"{task}/eval.jsonl", "structured", 2048) for task in TRAINING_TASKS)

UNSEEN = (
    Benchmark("hermes", "unseen", "hermes/eval.jsonl", "structured", 1024),
    Benchmark("sciknoweval_physics", "unseen", "sciknoweval_physics/eval.jsonl", "mcq_letter", 1024,
              "Question: ", "\n\n" + MCQ_INSTRUCTION),
    Benchmark("medqa", "unseen", "medqa/eval.jsonl", "structured", 1024),
    Benchmark("math500", "unseen", "math500/eval.jsonl", "boxed", 4096, "Problem: ", "\n\n" + MATH_INSTRUCTION),
    Benchmark("humanevalplus", "unseen", "humanevalplus/eval.jsonl", "code", 1536, "", "\n\n" + CODE_INSTRUCTION),
    Benchmark("convfinqa", "unseen", "convfinqa/eval.jsonl", "structured", 1024),
    Benchmark("winogrande", "unseen", "winogrande/eval.jsonl", "mcq_letter", 1024,
              "Question: ", "\n\n" + MCQ_INSTRUCTION),
)

BENCHMARKS = {b.name: b for b in SEEN + UNSEEN}
