"""Score the disclosed QAB Small practice examples."""

import json
import os
import stat
from pathlib import Path


def unique_fields(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate decision ID")
    return result


def read_submission(path):
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 16384:
                return {}
            return json.loads(stream.read(16385), object_pairs_hook=unique_fields)
    except (OSError, ValueError, RecursionError):
        return {}


def reward(answers, key):
    if not isinstance(answers, dict) or answers.keys() != key.keys():
        return 0.0
    if any(value not in ("A", "B", "C", "D", "E") for value in answers.values()):
        return 0.0
    return sum(answers[uid] == letter for uid, letter in key.items()) / len(key)


if __name__ == "__main__":
    key = json.loads(Path("/tests/reference.json").read_bytes())
    value = reward(read_submission("/app/submission.json"), key)
    output = Path("/logs/verifier")
    output.mkdir(exist_ok=True, parents=True)
    (output / "reward.txt").write_text(f"{value:.10f}\n")
