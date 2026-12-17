from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from datasets import load_dataset

OPENTHOUGHTS = "siyanzhao/Openthoughts_math_30k_opsd"

BENCHMARKS = {
    "aime24": ("HuggingFaceH4/aime_2024", "570f211d175479fff734b6592191877e2ae3a558c15979a59c87b995195c2009"),
    "aime25": ("yentinglin/aime_2025", "8371bf53ccfc39e9bd408b223f766fa6dcb397330239477be9f5e39168d24af1"),
    "hmmt25": ("MathArena/hmmt_feb_2025", "a3c564b2a3335d47de5ce2a1558fc18151bb04bbbd6d4b721fc907ff1b35f2cb"),
}

PROOF_GOLDS = {
    3974: r"360^{\circ}",
    4807: r"A \text{ is an infinite set.}",
    6651: r"\sum_{i=1}^{n}\frac{a_i}{a_{i+1}} \ge n",
    7700: r"A, B, C, D \text{ are concyclic.}",
    10294: r"9",
    13556: r"P(x)=a_n(x-x_0)^n",
    13890: r"\sum_{i=1}^{n} a_i b_i \le \sum_{i=1}^{n} a_i B_i",
}

_EMPHASIS = re.compile(r"\*\*|\*|__|~~|`")
_TEXT_COMMAND = re.compile(r"\\(?:text|mathrm|mbox|textbf|displaystyle)\s*\{[^{}]*\}")
_SPACERS = re.compile(r"\\[!,;:]|\\quad|\\qquad|\\ ")


def normalize_answer(answer: str) -> str:
    s = _TEXT_COMMAND.sub(" ", answer)
    s = _SPACERS.sub(" ", s)
    s = _EMPHASIS.sub("", s)
    for token in ("\\$", "$", "\\%", "%", "\\(", "\\)", "\\[", "\\]"):
        s = s.replace(token, "")
    s = s.strip().strip(":").strip()
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s).rstrip(".").strip()
    try:
        value = float(s)
        if not math.isfinite(value):
            return s
        return str(int(value)) if value == int(value) else str(value)
    except (ValueError, OverflowError):
        return s


def build_schedule(pids: list[int], output: Path) -> None:
    dataset = load_dataset(OPENTHOUGHTS, split="train")
    with output.open("w") as fh:
        for index, pid in enumerate(pids):
            row = dataset[pid]
            answer = str(row.get("Answer") or "").strip() or PROOF_GOLDS.get(pid, "")
            fh.write(json.dumps({
                "schedule_index": index,
                "pid": pid,
                "question": (row.get("Question") or row.get("problem") or "").strip(),
                "reference_solution": (row.get("COT_Reason") or row.get("solution") or "").strip(),
                "gold": normalize_answer(answer),
            }, ensure_ascii=False) + "\n")


def rows_sha256(dataset) -> str:
    digest = hashlib.sha256()
    for index, row in enumerate(dataset):
        digest.update(json.dumps({"index": index, **row}, sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()


def freeze_benchmark(name: str, output: Path) -> None:
    repo, expected = BENCHMARKS[name]
    dataset = load_dataset(repo, split="train")
    actual = rows_sha256(dataset)
    if actual != expected:
        print(f"warning: {name} rows differ from the evaluated snapshot ({actual} != {expected})")
    dataset.save_to_disk(str(output))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/math"))
    parser.add_argument("--pids", type=Path, default=Path("data/math/train_pids.txt"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pids = [int(x) for x in args.pids.read_text().split()]
    build_schedule(pids, args.out / "train_schedule.jsonl")
    for name in BENCHMARKS:
        freeze_benchmark(name, args.out / "benchmarks" / name)
    print(f"schedule: {len(pids)} rows; benchmarks: {', '.join(BENCHMARKS)}")


if __name__ == "__main__":
    main()
