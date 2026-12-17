from __future__ import annotations

import ast
import json
import re

from datasets import load_dataset

from multitask.tasks import MCQ_INSTRUCTION, NUMERIC_INSTRUCTION

LETTERS = "ABCDEFGHIJ"
MAX_QUESTION_CHARS = 6000
TOOL_INSTRUCTION = (
    "Decide which function call(s) answer the request. Think briefly, then give the "
    "calls on the last line after 'Calls:' as a JSON list of objects with keys "
    "\"name\" and \"arguments\", e.g. Calls: [{\"name\": \"f\", \"arguments\": {\"x\": 1}}]"
)
JSON_TAIL = ("Think briefly, then give the answer on the LAST line after 'Answer:' "
             "as JSON, e.g. {shape}")
TOX21_ASSAYS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
                "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def stream(repo, config=None, split="train"):
    return load_dataset(repo, config, split=split, streaming=True)


def _mcq(i, question, options, gold_index, rationale=""):
    return {"id": str(i), "kind": "mcq", "question": question, "options": list(options),
            "gold": LETTERS[int(gold_index)], "rationale": rationale}


def _tools_text(tools) -> str:
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except Exception:
            return tools[:4000]
    specs = [t.get("function", t) if isinstance(t, dict) else t for t in tools]
    return json.dumps(specs, ensure_ascii=False)[:4000]


def _parse_python_calls(text: str):
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    try:
        node = ast.parse(text, mode="eval").body
    except Exception:
        return None
    calls = []
    for element in getattr(node, "elts", []):
        if not isinstance(element, ast.Call):
            return None
        try:
            args = {k.arg: ast.literal_eval(k.value) for k in element.keywords}
        except Exception:
            return None
        calls.append({"name": ast.unparse(element.func), "arguments": args})
    return calls or None


def toolace():
    for i, r in enumerate(stream("Team-ACE/ToolACE")):
        conv = r["conversations"]
        if len(conv) < 2 or conv[0]["from"] != "user" or conv[1]["from"] != "assistant":
            continue
        calls = _parse_python_calls(conv[1]["value"])
        if not calls:
            continue
        tools = r["system"].split("Here is a list of functions in JSON format that you can invoke:")[-1]
        tools = tools.split("Should you decide")[0].strip()
        yield {"id": str(i), "kind": "tool_json", "question": conv[0]["value"], "tools": tools[:4000],
               "gold": json.dumps(calls)}


def hermes():
    for i, r in enumerate(stream("NousResearch/hermes-function-calling-v1", "func_calling_singleturn")):
        conv = r["conversations"]
        user = next((c["value"] for c in conv if c["from"] == "human"), None)
        reply = next((c["value"] for c in conv if c["from"] == "gpt"), "")
        calls = []
        for m in _TOOL_CALL.finditer(reply):
            try:
                call = json.loads(m.group(1))
                calls.append({"name": call["name"], "arguments": call.get("arguments", {})})
            except Exception:
                calls = []
                break
        if user and calls:
            yield {"id": str(i), "kind": "tool_json", "question": user, "tools": _tools_text(r["tools"]),
                   "gold": json.dumps(calls)}


def tox21():
    instruction = ("List every assay in which this molecule is ACTIVE (toxic), from this list only:\n"
                   + ", ".join(TOX21_ASSAYS) + "\n"
                   "NR-* are nuclear-receptor signalling assays, SR-* are stress-response assays.\n\n"
                   + JSON_TAIL.format(shape='Answer: ["NR-AhR", "SR-ARE"]. '
                                            'If it is inactive in all of them, answer Answer: []'))
    for i, r in enumerate(stream("scikit-fingerprints/MoleculeNet_Tox21")):
        values = {a: str(r.get(a)) for a in TOX21_ASSAYS}
        if all(v in ("None", "") for v in values.values()):
            continue
        gold = [a for a, v in values.items() if v.startswith("1")]
        yield {"id": str(i), "kind": "json_out", "question": "Molecule (SMILES): " + str(r["SMILES"]).strip(),
               "instruction": instruction, "gold": gold}


def medcalc():
    for i, r in enumerate(stream("nsk7153/MedCalc-Bench-Verified")):
        gold = str(r.get("Ground Truth Answer") or "").strip()
        if gold:
            yield {"id": str(i), "kind": "numeric", "gold": gold,
                   "question": f"Patient note:\n{r['Patient Note']}\n\nQuestion: {r['Question']}",
                   "rationale": (r.get("Ground Truth Explanation") or "")[:3000]}


def medqa():
    for i, r in enumerate(stream("GBaker/MedQA-USMLE-4-options")):
        keys = sorted(r["options"])
        yield _mcq(i, r["question"], [r["options"][k] for k in keys], keys.index(r["answer_idx"]))


def gsm8k():
    for i, r in enumerate(stream("openai/gsm8k", "main")):
        body, _, answer = r["answer"].partition("####")
        body = re.sub(r"<<[^>]*>>", "", body).strip()
        answer = answer.strip().replace(",", "")
        if answer:
            yield {"id": str(i), "kind": "numeric", "question": r["question"], "gold": answer, "rationale": body}


def sql_create_context():
    instruction = ("Write the SQL query that answers the question over that schema.\n\n"
                   "Think briefly, then give the query on the LAST line after 'Answer:', "
                   "e.g. Answer: SELECT COUNT(*) FROM head WHERE age > 56")
    for i, r in enumerate(stream("b-mc2/sql-create-context")):
        yield {"id": str(i), "kind": "program", "instruction": instruction, "gold": r["answer"],
               "question": f"Schema:\n{r['context']}\n\nQuestion: {r['question']}"}


def finqa():
    instruction = ("Write the calculation as a program in FinQA notation: the operators are "
                   "add, subtract, multiply, divide, exp, greater, and table_max/table_min/"
                   "table_sum/table_average, arguments are numbers or the result of an earlier "
                   "step written #0, #1, ...  Steps are separated by ', '.\n\n"
                   "Think briefly, then give the program on the LAST line after 'Answer:', "
                   "e.g. Answer: subtract(206588, 181001), divide(#0, 181001)")
    for i, r in enumerate(stream("wujian123/finqa")):
        qa = r.get("qa") or {}
        program = (qa.get("program") or "").strip()
        if not program or "none" in program.lower():
            continue
        table = "\n".join(" | ".join(str(c) for c in row) for row in (r.get("table") or [])[:20])
        context = (" ".join(r.get("pre_text") or [])[:2000] + "\n" + table + "\n"
                   + " ".join(r.get("post_text") or [])[:1000])
        yield {"id": str(i), "kind": "program", "instruction": instruction, "gold": program,
               "question": f"Filing excerpt:\n{context}\n\nQuestion: {qa.get('question', '')}"}


def convfinqa():
    for i, r in enumerate(stream("ChanceFocus/flare-convfinqa")):
        try:
            float(str(r["answer"]).replace(",", ""))
        except ValueError:
            continue
        yield {"id": str(i), "kind": "numeric", "question": r["query"], "gold": str(r["answer"])}


def commongen():
    instruction = ("Write ONE short everyday sentence that uses ALL of the given concepts. "
                   "Answer with the sentence only, on a single line, with no preamble.")
    for i, r in enumerate(stream("allenai/common_gen")):
        concepts = list(r["concepts"])
        yield {"id": str(i), "kind": "constraint", "instruction": instruction,
               "question": "Concepts: " + ", ".join(concepts), "gold": r["target"], "concepts": concepts}


SOURCES = {
    "tooluse": toolace, "science": tox21, "medical": medcalc, "math": gsm8k, "coding": sql_create_context,
    "finance": finqa, "commonsense": commongen, "hermes": hermes, "medqa": medqa, "convfinqa": convfinqa,
}


def _clip(text: str) -> str:
    text = str(text).strip()
    return text if len(text) <= MAX_QUESTION_CHARS else text[:MAX_QUESTION_CHARS] + " ..."


def user_message(rec: dict) -> str:
    kind, question = rec["kind"], _clip(rec["question"])
    if kind == "mcq":
        options = "\n".join(f"{LETTERS[i]}. {str(o).strip()}" for i, o in enumerate(rec["options"]))
        return f"Question: {question}\n\nOptions:\n{options}\n\n{MCQ_INSTRUCTION}"
    if kind == "numeric":
        return f"Question: {question}\n\n{NUMERIC_INSTRUCTION}"
    if kind == "tool_json":
        return f"Available functions:\n{rec['tools']}\n\nRequest: {question}\n\n{TOOL_INSTRUCTION}"
    if kind in ("json_out", "program", "constraint"):
        return f"{question}\n\n{rec['instruction']}"
    raise ValueError(kind)


def _closing(rec: dict) -> str:
    kind, gold = rec["kind"], rec["gold"]
    if kind == "mcq":
        return f"Answer: {gold}"
    if kind == "numeric":
        return f"Final Answer: {gold}"
    if kind == "tool_json":
        return "Calls: " + json.dumps(json.loads(gold) if isinstance(gold, str) else gold, ensure_ascii=False)
    if kind == "json_out":
        return "Answer: " + json.dumps(json.loads(gold) if isinstance(gold, str) else gold, ensure_ascii=False)
    if kind == "program":
        return f"Answer: {gold}"
    if kind == "constraint":
        return str(gold)
    raise ValueError(kind)


def demonstration(rec: dict) -> str:
    body = (rec.get("rationale") or "").strip()
    closing = _closing(rec)
    return f"{body}\n\n{closing}".strip() if body else closing
