from __future__ import annotations

import json
from pathlib import Path


def load_schedule(path: str | Path, needed: int) -> list[dict]:
    if needed <= 0:
        raise ValueError("needed must be positive")
    with Path(path).open() as fh:
        rows = [json.loads(line) for line in fh]
    if len(rows) < needed:
        raise ValueError(f"schedule has {len(rows)} rows, need {needed}")
    rows = rows[:needed]
    for index, row in enumerate(rows):
        if int(row["schedule_index"]) != index:
            raise ValueError("schedule_index must be contiguous from zero")
    return rows
