"""Format-matched control set: quantum mechanics MCQs from Nemotron-SFT-Science-v2 (CC BY-SA 4.0).

Each row becomes an answer-only example: the question with its options, one instruction line,
and the final letter that the source solution chose. Source solutions are model generated and
not verified here. The control measures the effect of quantum MCQ answer-only training.
"""

import json
import re
import urllib.request
from pathlib import Path

NEMOTRON = (
    "https://huggingface.co/datasets/nvidia/Nemotron-SFT-Science-v2/resolve/"
    "4fc66ae8ebca85ae373c2cea343afa7108085e18/syn_mcq.jsonl"
)
INSTRUCTION = "Reply with the single capital letter of the chosen option. No other text."
ANSWER = (
    r"Selected Option -> ([A-J])\b|Option Selected:\s*([A-J])\b|\*\*\(?([A-J])\)?\*\*"
    r"|\|([A-J])\||\\boxed\{([A-J])\}|answer is:?\s*\(?([A-J])\b"
    r"|Answer:\**\s*\(?([A-J])\b"
)
FORMAT = r"(?i)choose|select|answer|format|conclude|respon"
OPTION = r"^([A-J])\) "


def instruction(paragraph: str) -> bool:
    """A short paragraph with no option lines that tells the solver how to answer."""
    if re.search(OPTION, paragraph, flags=re.M) or len(paragraph) >= 300:
        return False
    return bool(re.search(FORMAT, paragraph))


def convert(row: dict) -> dict | None:
    meta = row.get("metadata") or {}
    if "quantum" not in str(meta.get("subtopic", "")).lower():
        return None
    user = row["messages"][0]["content"]
    final = [m for m in row["messages"] if m["role"] == "assistant"][-1]["content"] or ""
    found = re.findall(ANSWER, final)
    options = re.findall(OPTION, user, flags=re.M)
    if not found or not 4 <= len(options) <= 10:
        return None
    letter = [g for g in found[-1] if g][0]
    if letter not in options:
        return None
    question = "\n\n".join(p for p in user.split("\n\n") if not instruction(p))
    return {"prompt": f"{question}\n{INSTRUCTION}", "answer": letter}


def control_rows(n: int, path: Path | None = None) -> list[dict]:
    """First n convertible quantum mechanics MCQs, in file order."""
    out = []
    source = path.open() if path else urllib.request.urlopen(NEMOTRON, timeout=300)
    with source as stream:
        for raw in stream:
            line = raw.decode() if isinstance(raw, bytes) else raw
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            converted = convert(row)
            if converted:
                out.append(converted)
            if len(out) == n:
                return out
    raise ValueError(f"Only {len(out)} control rows found")
