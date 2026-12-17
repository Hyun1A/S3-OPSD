from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_from_disk
from math_verify import parse, verify
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

QUESTION_ID = {"aime24": "id", "aime25": "problem_idx", "hmmt25": "problem_idx"}
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def extract_boxed_answer(text: str) -> str | None:
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    depth, i = 0, idx
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                boxed = text[idx:i + 1]
                if boxed.startswith("\\boxed{") and boxed.endswith("}"):
                    return boxed[7:-1].strip()
                return None
        i += 1
    return None


def grade_answer(predicted: str | None, gold: str) -> bool:
    if predicted is None:
        return False
    try:
        pred = predicted if "$" in predicted else f"${predicted}$"
        ref = gold if "$" in gold else f"${gold}$"
        return verify(parse(ref, fallback_mode="no_fallback"),
                      parse(pred, fallback_mode="no_fallback"), timeout_seconds=5)
    except Exception:
        return _normalise(predicted) == _normalise(gold)


def _normalise(text: str) -> str:
    return text.replace("$", "").replace(" ", "").lower().strip()


def load_benchmark(path: str):
    loaded = load_from_disk(path)
    if isinstance(loaded, DatasetDict):
        loaded = loaded["train"] if "train" in loaded else next(iter(loaded.values()))
    return loaded


def evaluate(args) -> dict:
    dataset = load_benchmark(args.dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    engine_kwargs = {}
    if args.kv_cache_gb > 0:
        engine_kwargs["kv_cache_memory_bytes"] = int(args.kv_cache_gb * 2 ** 30)
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_memory_utilization, tensor_parallel_size=1,
              trust_remote_code=True, max_model_len=args.max_model_len, distributed_executor_backend="mp",
              model_impl="vllm", enforce_eager=False, seed=0, **engine_kwargs)

    problems = [str(row["problem"]) for row in dataset]
    golds = [str(row["answer"]) for row in dataset]
    ids = [row.get(QUESTION_ID[args.dataset], i) for i, row in enumerate(dataset)]
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{p}\n\n{INSTRUCTION}"}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True) for p in problems]
    params = SamplingParams(n=args.val_n, temperature=args.temperature, top_p=args.top_p, top_k=-1,
                            min_p=0.0, presence_penalty=0.0, max_tokens=args.max_new_tokens)
    started = time.time()
    outputs = llm.generate(prompts, params, use_tqdm=True)

    results, n_correct, n_pass, n_major, n_formatted = [], 0, 0, 0, 0
    for index, (output, problem, gold, qid) in enumerate(zip(outputs, problems, golds, ids)):
        texts = [c.text for c in output.outputs]
        preds = [extract_boxed_answer(t) for t in texts]
        correct = [grade_answer(p, gold) for p in preds]
        formatted = [p for p in preds if p is not None]
        majority = grade_answer(Counter(formatted).most_common(1)[0][0], gold) if formatted else False
        n_correct += sum(correct)
        n_pass += any(correct)
        n_major += majority
        n_formatted += len(formatted)
        results.append({
            "problem_id": qid, "problem_index": index, "problem": problem, "ground_truth": gold,
            "generations": [{"predicted_answer": p, "full_generation": t, "correct": c}
                            for p, t, c in zip(preds, texts, correct)],
            "num_correct": sum(correct), "pass_at_n": any(correct), "majority_vote_correct": majority,
        })
    total = len(problems) * args.val_n
    summary = {
        "model": args.model, "dataset": args.dataset, "val_n": args.val_n, "num_problems": len(problems),
        "temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens,
        "average_at_n_pct": 100.0 * n_correct / total,
        "pass_at_n_pct": 100.0 * n_pass / len(problems),
        "majority_vote_at_n_pct": 100.0 * n_major / len(problems),
        "format_rate": 100.0 * n_formatted / total,
        "wall_seconds": round(time.time() - started, 1),
        "results": results,
    }
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="base model or merged checkpoint directory")
    parser.add_argument("--dataset", required=True, choices=sorted(QUESTION_ID))
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--val_n", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_new_tokens", type=int, default=38912)
    parser.add_argument("--max_model_len", type=int, default=40960)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--kv_cache_gb", type=float, default=float(os.environ.get("VLLM_KV_CACHE_GB", 0) or 0))
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
