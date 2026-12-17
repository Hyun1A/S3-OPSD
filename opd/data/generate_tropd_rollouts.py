from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from opd.data.schedule import load_schedule
from opd.trainers.collator import SelfDistillationCollator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--schedule", default="data/math/train_schedule.jsonl")
    ap.add_argument("--rows", type=int, default=16000)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-length", type=int, default=20000)
    ap.add_argument("--temperature", type=float, default=1.1)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    ap.add_argument("--batch", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = load_schedule(args.schedule, args.rows)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    collator = SelfDistillationCollator(tokenizer, max_length=args.max_length, teacher_thinking=False,
                                        teacher_prompt_style="opsd")

    done = set()
    if out.is_file():
        done = {json.loads(line)["schedule_index"] for line in out.open() if line.strip()}
    todo = [r for r in rows if int(r["schedule_index"]) not in done]
    prompt_ids = {}
    for start in range(0, len(todo), 64):
        chunk = todo[start:start + 64]
        batch = collator([{"problem": r["question"], "solution": r["reference_solution"]} for r in chunk])
        for r, ids, n in zip(chunk, batch["teacher_prompts"], batch["teacher_prompt_lengths_per_example"].tolist()):
            prompt_ids[int(r["schedule_index"])] = ids[:n].tolist()

    if todo:
        llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_memory_utilization,
                  max_model_len=args.max_length + args.max_tokens, max_num_seqs=256, seed=args.seed,
                  enforce_eager=False)
        params = SamplingParams(n=1, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                max_tokens=args.max_tokens)
        with out.open("a") as fh:
            for start in range(0, len(todo), args.batch):
                chunk = todo[start:start + args.batch]
                outputs = llm.generate([{"prompt_token_ids": prompt_ids[int(r["schedule_index"])]} for r in chunk],
                                       sampling_params=params, use_tqdm=True)
                for r, o in zip(chunk, outputs):
                    fh.write(json.dumps({"schedule_index": int(r["schedule_index"]), "pid": int(r["pid"]),
                                         "token_ids": list(o.outputs[0].token_ids)}) + "\n")
                fh.flush()
    out.with_suffix(".meta.json").write_text(json.dumps({"complete": True, "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
