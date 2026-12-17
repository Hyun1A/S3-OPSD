from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from opd.evaluation.fill_shared_kv import fill_missing_tensors

PROCESSOR_SIDECARS = ("processor_config.json", "preprocessor_config.json", "chat_template.json",
                      "video_preprocessor_config.json")


def merge(base: Path, checkpoint: Path, output: Path) -> None:
    if (output / "config.json").is_file():
        print(json.dumps({"event": "merge_skipped", "output": str(output)}))
        return
    if not ((checkpoint / "adapter_model.safetensors").is_file() or (checkpoint / "adapter_model.bin").is_file()):
        raise FileNotFoundError(f"no LoRA adapter in {checkpoint}")
    tmp = output.with_name(output.name + f".tmp.{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": "cpu"},
                                                     low_cpu_mem_usage=True, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False, torch_device="cpu",
                                          low_cpu_mem_usage=True)
        model = model.merge_and_unload(safe_merge=True)
        if any("lora_" in name for name, _ in model.named_parameters()):
            raise RuntimeError("LoRA parameters remain after merging")
        model.save_pretrained(tmp, safe_serialization=True, max_shard_size="4GB")
        tokenizer_source = checkpoint if (checkpoint / "tokenizer.json").is_file() else base
        AutoTokenizer.from_pretrained(tokenizer_source).save_pretrained(tmp)
        for name in PROCESSOR_SIDECARS:
            if (base / name).is_file() and not (tmp / name).is_file():
                shutil.copy2(base / name, tmp / name)
        added = fill_missing_tensors(base, tmp)
        os.replace(tmp, output)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(json.dumps({"event": "merge_complete", "output": str(output), "filled_tensors": added}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = args.base_model if args.base_model.is_dir() else Path(snapshot_download(str(args.base_model)))
    merge(base.resolve(), args.checkpoint.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
