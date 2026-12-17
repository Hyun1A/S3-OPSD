from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from opd.evaluation.evaluate_math import extract_boxed_answer, grade_answer

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ANSWER_LINE = re.compile(r"(?:^|\n)\s*(?:\*\*)?answer(?:\*\*)?\s*[::]\s*(.+)", re.IGNORECASE)
_ANSWER_INLINE = re.compile(r"(?:\*\*)?answer(?:\*\*)?\s*[::]\s*\(?\s*([A-J])\b", re.IGNORECASE)
_FINAL_LINE = re.compile(r"(?:^|\n)\s*(?:\*\*)?final\s*answer(?:\*\*)?\s*[::]\s*(.+)", re.IGNORECASE | re.DOTALL)
_BARE_LETTER = re.compile(r"\b([A-J])\b")
_NUMBER = re.compile(r"[-+]?\$?\s*\d[\d,]*\.?\d*\s*%?")
_CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_ANY_FENCE = re.compile(r"```[a-zA-Z]*\s*\n(.*?)```", re.S)
_CALLS = re.compile(r"Calls:\s*(\[.*\])", re.S)
_ANSWER_TAIL = re.compile(r"Answer\s*:\s*(.*)", re.S)
_SHORT_CLOSING = 40


def strip_thinking(text: str) -> str:
    text = _THINK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text


def extract_mcq_letter(text: str, n_options: int = 5) -> str | None:
    body = strip_thinking(text)
    valid = {chr(ord("A") + i) for i in range(n_options)}
    for raw in reversed(_ANSWER_LINE.findall(body)):
        m = _BARE_LETTER.search(raw.strip().upper())
        if m and m.group(1) in valid:
            return m.group(1)
    lines = [line.strip() for line in body.strip().split("\n") if line.strip()]
    if not lines:
        return None
    for m in reversed(list(_ANSWER_INLINE.finditer(lines[-1]))):
        if m.group(1).upper() in valid:
            return m.group(1).upper()
    last = re.sub(r"[*_`#>]", "", lines[-1]).strip()
    if len(last) > _SHORT_CLOSING:
        return None
    letters = {m.group(1) for m in _BARE_LETTER.finditer(last.upper())} & valid
    return next(iter(letters)) if len(letters) == 1 else None


def extract_final_answer(text: str) -> str | None:
    body = strip_thinking(text)
    hits = _FINAL_LINE.findall(body)
    if hits:
        return hits[-1].strip().split("\n")[0].strip()
    lines = [line.strip() for line in body.strip().split("\n") if line.strip()]
    return lines[-1] if lines else None


def to_number(raw: str) -> float | None:
    m = _NUMBER.search(raw.replace(" ", ""))
    if not m:
        return None
    token = m.group(0).replace(",", "").replace("$", "").replace(" ", "")
    percent = token.endswith("%")
    try:
        value = float(token.rstrip("%"))
    except ValueError:
        return None
    return value / 100.0 if percent else value


def grade_numeric(completion: str, gold) -> dict:
    raw = extract_final_answer(completion)
    pred = to_number(raw) if raw else None
    ref = to_number(str(gold))
    if pred is None or ref is None:
        return {"correct": False, "parsed": pred is not None}
    tol = max(1e-4, abs(ref) * 1e-3)
    ok = abs(pred - ref) <= tol
    if not ok and abs(ref) <= 1.0:
        ok = abs(pred / 100.0 - ref) <= tol or abs(pred - ref * 100.0) <= max(1e-2, abs(ref))
    return {"correct": bool(ok), "parsed": True}


def extract_code(text: str) -> str | None:
    body = strip_thinking(text)
    blocks = _CODE_FENCE.findall(body)
    if blocks:
        return blocks[-1].strip()
    stripped = body.strip()
    if not stripped:
        return None
    try:
        ast.parse(stripped)
    except SyntaxError:
        return None
    return stripped


def run_python_tests(code: str, test_code: str, preamble: str = "", timeout: int = 20,
                     pytest_args: list[str] | None = None) -> dict:
    workdir = tempfile.mkdtemp(prefix="mt_code_")
    try:
        (Path(workdir) / "solution.py").write_text(code)
        (Path(workdir) / "test_solution.py").write_text(f"{preamble}\n{test_code}" if preamble else test_code)
        env = dict(os.environ, PYTHONPATH=workdir, PYTHONDONTWRITEBYTECODE="1")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-x", "-q", "--no-header", "-p", "no:cacheprovider",
                 *(pytest_args or []), "test_solution.py"],
                cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout, start_new_session=True)
        except subprocess.TimeoutExpired:
            return {"passed": False, "stderr": "timeout"}
        if proc.returncode == 5:
            return {"passed": False, "stderr": proc.stderr, "harness_error": "no tests collected"}
        return {"passed": proc.returncode == 0, "stderr": proc.stderr}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _norm_call(call: dict):
    args = call.get("arguments", call.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    return str(call.get("name", "")).strip(), json.dumps(args, sort_keys=True, ensure_ascii=False)


def grade_tool_json(completion: str, gold) -> dict:
    matches = list(_CALLS.finditer(strip_thinking(completion)))
    if not matches:
        return {"correct": False, "parsed": False}
    try:
        pred = json.loads(matches[-1].group(1))
        gold = json.loads(gold) if isinstance(gold, str) else gold
        return {"correct": sorted(map(_norm_call, pred)) == sorted(map(_norm_call, gold)), "parsed": True}
    except Exception:
        return {"correct": False, "parsed": False}


def _answer_tail(completion: str) -> str | None:
    hits = _ANSWER_TAIL.findall(strip_thinking(completion))
    return hits[-1].strip() if hits else None


def _json_after_answer(completion: str):
    tail = _answer_tail(completion)
    if tail is None:
        return None
    tail = tail.strip().strip("`")
    if tail.startswith("json"):
        tail = tail[4:].lstrip()
    start = next((i for i, c in enumerate(tail) if c in "[{"), None)
    if start is None:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(tail[start:])
        return value
    except ValueError:
        return None


def _canon(x):
    if isinstance(x, list):
        return tuple(sorted(json.dumps(_canon(i), sort_keys=True, ensure_ascii=False) for i in x))
    if isinstance(x, dict):
        return {k.strip().lower(): _canon(v) for k, v in x.items()}
    if isinstance(x, str):
        return " ".join(x.split()).strip().lower()
    if isinstance(x, (int, float)):
        return float(x)
    return x


def _items(value) -> set:
    if isinstance(value, dict):
        return {f"{str(k).strip().lower()}:{json.dumps(_canon(x), sort_keys=True)}"
                for k, vs in value.items() for x in (vs if isinstance(vs, list) else [vs])}
    if isinstance(value, list):
        return {json.dumps(_canon(x), sort_keys=True) for x in value}
    return {json.dumps(_canon(value), sort_keys=True)}


def grade_json_out(record: dict, completion: str) -> dict:
    got = _json_after_answer(completion)
    if got is None:
        return {"correct": 0.0, "parsed": False}
    gold = json.loads(record["gold"]) if isinstance(record["gold"], str) else record["gold"]
    g, p = _items(gold), _items(got)
    if not g and not p:
        return {"correct": 1.0, "parsed": True}
    return {"correct": 2 * len(g & p) / (len(g) + len(p)), "parsed": True}


def _norm_program(s: str) -> str:
    s = s.strip().strip("`").strip()
    if s.lower().startswith("sql"):
        s = s[3:].lstrip()
    s = s.split("\n")[0] if "\n" not in s.strip() else " ".join(s.split())
    return " ".join(s.replace('"', "'").split()).rstrip(";").lower()


def grade_program(record: dict, completion: str) -> dict:
    tail = _answer_tail(completion)
    if tail is None:
        blocks = _ANY_FENCE.findall(strip_thinking(completion).strip())
        if not blocks:
            return {"correct": False, "parsed": False}
        tail = blocks[-1]
    return {"correct": _norm_program(tail) == _norm_program(str(record["gold"])), "parsed": True}


def grade_constraint(record: dict, completion: str) -> dict:
    body = strip_thinking(completion).strip()
    tail = _answer_tail(completion) or body
    line = " ".join(tail.split())
    parsed = bool(line) and len(line.split()) <= 60 and "\n" not in tail.strip()
    low = line.lower()
    ok = all(any(c.lower() + suffix in low for suffix in ("", "s", "es", "ed", "d", "ing"))
             for c in record["concepts"])
    return {"correct": bool(parsed and ok), "parsed": parsed}


def grade_structured(record: dict, completion: str) -> dict:
    kind = record["kind"]
    if kind == "mcq":
        pred = extract_mcq_letter(completion, len(record["options"]))
        return {"correct": pred is not None and pred == record["gold"], "parsed": pred is not None}
    if kind == "numeric":
        return grade_numeric(completion, record["gold"])
    if kind == "tool_json":
        return grade_tool_json(completion, record["gold"])
    if kind == "json_out":
        return grade_json_out(record, completion)
    if kind == "program":
        return grade_program(record, completion)
    if kind == "constraint":
        return grade_constraint(record, completion)
    raise ValueError(f"unknown structured kind {kind!r}")


def grade(answer_kind: str, completion: str, row: dict) -> dict:
    if answer_kind == "structured":
        out = grade_structured(row["record"], completion)
        return {"correct": bool(out.get("correct")), "parsed": bool(out.get("parsed", True))}
    if answer_kind == "boxed":
        pred = extract_boxed_answer(strip_thinking(completion))
        return {"correct": bool(pred) and grade_answer(pred, str(row["gold"])), "parsed": bool(pred)}
    if answer_kind == "mcq_letter":
        pred = extract_mcq_letter(completion, len(row.get("options") or []) or 5)
        return {"correct": pred is not None and pred == str(row["gold"]).strip().upper(),
                "parsed": pred is not None}
    if answer_kind == "code":
        code = extract_code(completion)
        if code is None:
            return {"correct": False, "parsed": False}
        result = run_python_tests(code, row["test"], row.get("test_preamble", ""), pytest_args=row.get("pytest_args"))
        return {"correct": result["passed"], "parsed": True}
    raise ValueError(f"unknown answer_kind {answer_kind!r}")
