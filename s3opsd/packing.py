from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PackedBatch:
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    keep: torch.Tensor
    sizes: list[int]


def pack_rows(input_ids: torch.Tensor, attention_mask: torch.Tensor, per_row: list[list[int]],
              prompt_len: int) -> PackedBatch | None:
    mask = attention_mask.bool()
    ids, pos, keep, sizes = [], [], [], []
    offset = 0
    for i in range(input_ids.shape[0]):
        real = mask[i].nonzero(as_tuple=False).view(-1)
        if real.numel() == 0 or int(real[0]) != 0:
            return None
        wanted = per_row[i]
        if wanted:
            need = torch.tensor([prompt_len + k - 1 for k in wanted], device=real.device, dtype=real.dtype)
            j = torch.searchsorted(real, need).clamp(max=real.numel() - 1)
            if not bool((real[j] == need).all()):
                return None
            keep.append(j + offset)
        sizes.append(len(wanted))
        ids.append(input_ids[i, real])
        pos.append(real)
        offset += real.numel()
    if not keep:
        return None
    return PackedBatch(input_ids=torch.cat(ids)[None], position_ids=torch.cat(pos)[None],
                       keep=torch.cat(keep), sizes=sizes)


def split_rows(flat: torch.Tensor, sizes: list[int]) -> list[torch.Tensor | None]:
    out, offset = [], 0
    for n in sizes:
        out.append(flat[offset:offset + n] if n else None)
        offset += n
    return out
