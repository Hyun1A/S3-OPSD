from __future__ import annotations

import json
import os

import torch


def apply_memory_budget() -> None:
    budget_gb = float(os.environ.get("GPU_MEMORY_BUDGET_GB", "0") or 0)
    if budget_gb <= 0 or not torch.cuda.is_available():
        return
    rank = int(os.environ.get("LOCAL_RANK", 0))
    total = torch.cuda.get_device_properties(rank).total_memory
    fraction = min(1.0, budget_gb * 2 ** 30 / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device=rank)
    print(json.dumps({"event": "gpu_memory_budget", "budget_gb": budget_gb, "fraction": round(fraction, 4),
                      "device_total_gb": round(total / 2 ** 30, 1), "local_rank": rank}), flush=True)
