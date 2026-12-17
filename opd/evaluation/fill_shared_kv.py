from __future__ import annotations

import json
import re
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

_KV_SHARING = re.compile(r"self_attn\.(?:k_proj|v_proj|k_norm)\.")


def _tensor_index(directory: Path) -> dict[str, Path]:
    index = {}
    for file in sorted(directory.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as fh:
            for key in fh.keys():
                index[key] = file
    return index


def fill_missing_tensors(base: Path, model: Path) -> int:
    have, want = _tensor_index(model), _tensor_index(base)
    missing = sorted(k for k in set(want) - set(have) if _KV_SHARING.search(k))
    if not missing:
        return 0
    tensors = {}
    for key in missing:
        with safe_open(str(want[key]), framework="pt") as fh:
            tensors[key] = fh.get_tensor(key)
    extra = model / "model-shared-kv.safetensors"
    save_file(tensors, str(extra), metadata={"format": "pt"})
    index_file = model / "model.safetensors.index.json"
    if index_file.is_file():
        index = json.loads(index_file.read_text())
        index["weight_map"].update({k: extra.name for k in missing})
        index.setdefault("metadata", {})["total_size"] = \
            index.get("metadata", {}).get("total_size", 0) + extra.stat().st_size
        index_file.write_text(json.dumps(index, indent=2))
    return len(missing)
