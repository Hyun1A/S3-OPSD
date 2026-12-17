from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

from multitask.data.sources import SOURCES, demonstration, user_message
from multitask.grading import run_python_tests
from multitask.tasks import TRAINING_TASKS

SCAN, N_EVAL, N_TRAIN = 8000, 300, 3200
MIXTURE_SEED, PROMPTS_PER_STEP = 20260923, 32
SPLIT_SEED = 20260916
LETTERS = "ABCDEFGHIJ"
EVALPLUS_PREAMBLE = "from solution import *\n"
EVALPLUS_PYTEST_ARGS = ["-o", "python_functions=check_evalplus*"]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def materialize(name: str) -> tuple[list[dict], list[dict]]:
    rows = []
    for record in SOURCES[name]():
        rows.append(record)
        if len(rows) >= SCAN:
            break
    random.Random(0).shuffle(rows)
    return rows[N_EVAL:N_EVAL + N_TRAIN], rows[:N_EVAL]


def structured_eval_rows(records: list[dict]) -> list[dict]:
    return [{"eval_index": i, "question": user_message(r), "gold": r["gold"], "record": r}
            for i, r in enumerate(records)]


def build_mixture(pools: dict[str, list[tuple[int, dict]]], steps: int) -> list[dict]:
    rng = random.Random(MIXTURE_SEED)
    order = {t: rng.sample(range(len(pools[t])), len(pools[t])) for t in TRAINING_TASKS}
    cursor = {t: 0 for t in TRAINING_TASKS}

    def draw(task):
        if cursor[task] >= len(order[task]):
            order[task] = rng.sample(range(len(pools[task])), len(pools[task]))
            cursor[task] = 0
        item = pools[task][order[task][cursor[task]]]
        cursor[task] += 1
        return item

    weights = [len(pools[t]) for t in TRAINING_TASKS]
    offsets = {t: (i + 1) * 1_000_000 for i, t in enumerate(TRAINING_TASKS)}
    seen, rows = set(), []
    for index in range(steps * PROMPTS_PER_STEP):
        task = rng.choices(TRAINING_TASKS, weights=weights, k=1)[0]
        source_index, record = draw(task)
        pid = offsets[task] + source_index
        occurrence = 1
        while (pid, occurrence) in seen:
            occurrence += 1
        seen.add((pid, occurrence))
        rows.append({"schedule_index": index, "pid": pid, "occurrence": occurrence, "domain": task,
                     "question": user_message(record), "reference_solution": demonstration(record),
                     "gold": record["gold"], "record": record})
    return rows


def _options_block(options: list[str]) -> str:
    return "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(options))


def sciknoweval_physics() -> list[dict]:
    path = hf_hub_download("hicai-zju/SciKnowEval", "data/v1/sciknoweval_test_v1.jsonl", repo_type="dataset")
    kept = []
    for line in open(path):
        r = json.loads(line)
        if r.get("domain") != "Physics" or (r.get("details") or {}).get("level") != "L3":
            continue
        if r.get("type") in ("mcq-4-choices", "mcq-2-choices"):
            options = list((r.get("choices") or {}).get("text") or [])
            gold = str(r.get("answerKey") or "").strip().upper()
            if not options or gold not in LETTERS[:len(options)]:
                continue
        elif r.get("type") == "true_or_false":
            answer = str(r.get("answer") or "").strip().lower()
            if answer not in ("yes", "no"):
                continue
            options, gold = ["Yes", "No"], "A" if answer == "yes" else "B"
        else:
            continue
        kept.append({"question": f"{r['question']}\n\n{_options_block(options)}", "gold": gold, "options": options})
    index = list(range(len(kept)))
    random.Random(SPLIT_SEED).shuffle(index)
    n_train, n_val = int(round(len(kept) * 0.75)), int(round(len(kept) * 0.05))
    return [kept[i] for i in index[n_train + n_val:]]


def math500() -> list[dict]:
    frame = pd.read_json(hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset"), lines=True)
    return [{"question": str(r.problem), "gold": str(r.answer)} for r in frame.itertuples(index=False)]


def _evalplus_test(test_body: str, entry_point: str) -> str:
    body = test_body.rstrip()
    if re.search(r"^\s*def\s+check\s*\(", body, re.MULTILINE):
        return f"{body}\n\ndef check_evalplus_case():\n    check({entry_point})\n"
    return f"{body}\n\ndef check_evalplus_case():\n    pass\n"


def humanevalplus() -> list[dict]:
    local = Path(snapshot_download("evalplus/humanevalplus", repo_type="dataset", allow_patterns=["data/*"]))
    frame = pd.read_parquet(next((local / "data").glob("test-*.parquet")))
    rows = [{"question": ("Complete the following Python function. Return the full function definition, "
                          f"including the signature.\n\n```python\n{r.prompt}```"),
             "gold": str(r.entry_point), "task_id": str(r.task_id),
             "test": _evalplus_test(str(r.test), str(r.entry_point)),
             "test_preamble": EVALPLUS_PREAMBLE, "pytest_args": EVALPLUS_PYTEST_ARGS,
             "canonical": str(r.prompt) + str(r.canonical_solution)}
            for r in frame.itertuples(index=False)]

    def passes(row):
        return run_python_tests(row["canonical"], row["test"], row["test_preamble"], timeout=45,
                                pytest_args=row["pytest_args"])["passed"]

    with ThreadPoolExecutor(max_workers=24) as pool:
        keep = list(pool.map(passes, rows))
    return [{k: v for k, v in row.items() if k != "canonical"} for row, ok in zip(rows, keep) if ok]


def winogrande() -> list[dict]:
    local = Path(snapshot_download("allenai/winogrande", repo_type="dataset",
                                   allow_patterns=["winogrande_debiased/validation-*"]))
    frame = pd.read_parquet(next((local / "winogrande_debiased").glob("validation-*.parquet")))
    rows = []
    for r in frame.itertuples(index=False):
        key = str(r.answer).strip()
        if key in ("1", "2"):
            options = [str(r.option1), str(r.option2)]
            rows.append({"question": f"Fill the blank '_' in the sentence.\n\n{r.sentence}\n\n{_options_block(options)}",
                         "gold": LETTERS[int(key) - 1], "options": options})
    rng = random.Random(SPLIT_SEED + 100)
    for size in (14042, 10042):
        rng.shuffle(list(range(size)))
    index = list(range(len(rows)))
    rng.shuffle(index)
    return [rows[i] for i in sorted(index[:1000])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/multitask"))
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()

    pools = {}
    for name in (*TRAINING_TASKS, "hermes", "medqa", "convfinqa"):
        train, evaluation = materialize(name)
        write_jsonl(args.out / name / "eval.jsonl", structured_eval_rows(evaluation))
        if name in TRAINING_TASKS:
            order = list(range(len(train)))
            random.Random(0).shuffle(order)
            pools[name] = [(j, train[j]) for j in order]
        print(f"{name}: {len(train)} train / {len(evaluation)} eval rows")
    write_jsonl(args.out / "train" / "mixture.jsonl", build_mixture(pools, args.steps))

    for name, builder in (("sciknoweval_physics", sciknoweval_physics), ("math500", math500),
                          ("humanevalplus", humanevalplus), ("winogrande", winogrande)):
        rows = builder()
        write_jsonl(args.out / name / "eval.jsonl", [{"eval_index": i, **r} for i, r in enumerate(rows)])
        print(f"{name}: {len(rows)} eval rows")


if __name__ == "__main__":
    main()
