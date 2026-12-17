from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

from .grading import grade
from .tasks import BENCHMARKS


def _load_checkpoint(worker, path: str) -> int:
    from safetensors import safe_open

    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))

    def weights():
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as fh:
                for name in fh.keys():
                    yield name, fh.get_tensor(name)

    loaded = worker.model_runner.model.load_weights(weights())
    return len(loaded) if loaded is not None else -1


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate_benchmark(llm, tokenizer, benchmark, data_dir: Path, seed: int) -> dict:
    from vllm import SamplingParams

    rows = read_jsonl(data_dir / benchmark.manifest)[:benchmark.limit]
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": benchmark.user_message(r["question"])}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for r in rows]
    params = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=benchmark.max_new_tokens, seed=seed)
    started = time.time()
    texts = [o.outputs[0].text for o in llm.generate(prompts, params, use_tqdm=False)]
    if benchmark.answer_kind == "code":
        with ThreadPoolExecutor(max_workers=16) as pool:
            verdicts = list(pool.map(lambda rt: grade("code", rt[1], rt[0]), zip(rows, texts)))
    else:
        verdicts = [grade(benchmark.answer_kind, t, r) for r, t in zip(rows, texts)]
    return {
        "benchmark": benchmark.name, "split": benchmark.split, "rows": len(rows),
        "accuracy": round(sum(v["correct"] for v in verdicts) / max(1, len(verdicts)), 4),
        "parse_rate": round(sum(v["parsed"] for v in verdicts) / max(1, len(verdicts)), 4),
        "max_new_tokens": benchmark.max_new_tokens, "seconds": round(time.time() - started, 1),
        "records": [{"eval_index": r.get("eval_index"), "completion": t, **v} for r, t, v in zip(rows, texts, verdicts)],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run directory holding checkpoint-<step>")
    parser.add_argument("--steps", required=True, help="comma-separated checkpoint steps; 0 = base model")
    parser.add_argument("--data", default="data/multitask")
    parser.add_argument("--results", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer
    from vllm import LLM

    benchmarks = [BENCHMARKS[name] for name in args.benchmarks.split(",")]
    steps = [int(s) for s in args.steps.split(",") if s]
    models = [args.base_model if k == 0 else str(Path(args.run) / f"checkpoint-{k}") for k in steps]
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    llm = LLM(model=models[0], tokenizer=args.base_model,
              max_model_len=min(20480, max(b.max_new_tokens for b in benchmarks) + 8192),
              gpu_memory_utilization=args.gpu_memory_utilization, dtype="bfloat16", seed=args.seed,
              enforce_eager=False)
    for i, (step, model) in enumerate(zip(steps, models)):
        if i > 0:
            llm.collective_rpc(_load_checkpoint, args=(model,))
            llm.reset_prefix_cache()
        out = Path(args.results) / f"step{step:03d}"
        out.mkdir(parents=True, exist_ok=True)
        summary = {}
        for benchmark in benchmarks:
            result = evaluate_benchmark(llm, tokenizer, benchmark, Path(args.data), args.seed)
            (out / f"{benchmark.name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
            summary[benchmark.name] = {k: result[k] for k in ("split", "accuracy", "parse_rate", "rows")}
            print(f"step {step} {benchmark.name}: {result['accuracy']}", flush=True)
        seen = [v["accuracy"] for v in summary.values() if v["split"] == "seen"]
        unseen = [v["accuracy"] for v in summary.values() if v["split"] == "unseen"]
        summary["mean_seen"] = sum(seen) / len(seen) if seen else None
        summary["mean_unseen"] = sum(unseen) / len(unseen) if unseen else None
        (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
