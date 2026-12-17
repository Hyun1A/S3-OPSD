from __future__ import annotations

import re

from math_verify import parse, verify


def extract_boxed_answer(text: str) -> str | None:
    think_end = text.rfind("</think>")
    search = text[think_end + len("</think>"):] if think_end != -1 else text
    idx = search.find(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth, i = 1, start
    while i < len(search) and depth > 0:
        if search[i] == "{":
            depth += 1
        elif search[i] == "}":
            depth -= 1
        i += 1
    return search[start:i - 1].strip() if depth == 0 else None


def _ratio_to_fraction(answer: str | None) -> str | None:
    if answer is None:
        return None
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)\s*", answer)
    return rf"\frac{{{m.group(1)}}}{{{m.group(2)}}}" if m else answer


def reward_correctness(completions, Answer, **kwargs) -> list[float]:
    rewards = []
    for completion, gold in zip(completions, Answer):
        pred = extract_boxed_answer(completion)
        reward = 0.0
        gold_parsed = parse(gold)
        pred_parsed = parse(_ratio_to_fraction(pred))
        if gold_parsed is not None and pred_parsed is not None:
            try:
                reward = 1.0 if verify(gold_parsed, pred_parsed) else 0.0
            except Exception:
                pass
        if reward == 0.0:
            pred_norm = re.sub(r"\s+", "", pred or "").lower()
            gold_norm = re.sub(r"\s+", "", gold or "").lower()
            if pred_norm and pred_norm == gold_norm:
                reward = 1.0
        rewards.append(reward)
    return rewards
