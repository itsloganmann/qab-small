"""Frozen splits and no-model baselines for QAB-XFER-001 v0.1.

Data: QAB Small train.jsonl at itsloganmann/qab-small 3bc74c5 (1,152 labeled decisions).
The estimator and option-medoid rule follow qab-small/results/check_shortcuts.py.
No evaluation answers from eval.jsonl are used.
"""

import hashlib
import json
import urllib.request
from math import erf, pi, sin, sqrt
from pathlib import Path

QAB_COMMIT = "3bc74c5"
QAB_URL = f"https://raw.githubusercontent.com/itsloganmann/qab-small/{QAB_COMMIT}/train.jsonl"
QAB_SHA256 = "05a20d3ca19c34587cc8dc969d431822061fb5ed0fc57599e9e4d871ef804f5d"
KEYS = ("hold", "a", "b", "c", "d")
LETTERS = "ABCDE"

# Split X: train on pulse designs, test on readout designs (cross-family).
# Split D: hold out the last three readout designs in sorted order (unseen designs).
HELD_OUT_DESIGNS = ("readout-12", "readout-14", "readout-15")
SPLITS = ("X", "D")


def fetch(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(QAB_URL, timeout=120) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != QAB_SHA256:
        raise ValueError(f"train.jsonl digest {digest} does not match the frozen digest")
    return path


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        window, data = next(iter(json.loads(row["prompt"].splitlines()[-3])["windows"].items()))
        family = "pulse" if row["task"].startswith("control-") else "readout"
        rows.append({
            "id": row["id"], "task": row["task"], "group": row["group"], "family": family,
            "window": window, "prompt": row["prompt"], "answer": row["answer"], "data": data,
        })
    if len(rows) != 1152:
        raise ValueError(f"Expected 1152 rows, found {len(rows)}")
    return rows


def split(rows: list[dict], name: str) -> tuple[list[dict], list[dict]]:
    if name == "X":
        train = [r for r in rows if r["family"] == "pulse"]
        test = [r for r in rows if r["family"] == "readout"]
    elif name == "D":
        train = [r for r in rows if r["task"] not in HELD_OUT_DESIGNS]
        test = [r for r in rows if r["task"] in HELD_OUT_DESIGNS]
    else:
        raise ValueError(name)
    if {r["group"] for r in train} & {r["group"] for r in test}:
        raise ValueError("A group appears in both train and test")
    return train, test


def _vector(option: dict) -> list[float]:
    return option["correction"] if "correction" in option else option["rule"]


def estimate(option: dict, observed: dict) -> float:
    """Estimated success of an option from the calibration summary in the prompt."""
    if "correction" in option:
        x, y, z = [a + b for a, b in zip(option["correction"], observed["drive_residual_mean"])]
        x += pi
        radius = sqrt(x * x + y * y + z * z)
        return (x / radius * sin(radius / 2)) ** 2 if radius else 0.0
    a, b, threshold = option["rule"]
    cov = observed["calibration_covariance"]
    scale = sqrt(2 * (a * a * cov[0][0] + 2 * a * b * cov[0][1] + b * b * cov[1][1]))
    p, q = [erf((a * i + b * j - threshold) / scale) for i, j in observed["calibration_means"]]
    return (2 + q - p) / 4


def _rehearsal(option: dict) -> float:
    if "correction" in option:
        return option["rehearsal_passes"]
    return sum(option["rehearsal_correct"])


def _argmax(values: list[float]) -> int:
    return max(range(len(values)), key=lambda i: values[i])


def baselines(row: dict) -> dict[str, str]:
    """Letters chosen by four no-model rules. Ties resolve in A to E order."""
    options = [row["data"]["options"][k] for k in KEYS]
    vectors = [_vector(o) for o in options]
    medoid_cost = [sum((x - y) ** 2 for v in vectors for x, y in zip(u, v)) for u in vectors]
    return {
        "hold": "A",
        "options_only": LETTERS[min(range(5), key=lambda i: medoid_cost[i])],
        "rehearsal": LETTERS[_argmax([_rehearsal(o) for o in options])],
        "calibration": LETTERS[_argmax([estimate(o, row["data"]) for o in options])],
    }


def manifest(rows: list[dict]) -> dict:
    out = {"qab_commit": QAB_COMMIT, "qab_sha256": QAB_SHA256, "splits": {}}
    for name in SPLITS:
        train, test = split(rows, name)
        rules = [baselines(r) for r in test]
        hard = [i for i, r in enumerate(test) if rules[i]["options_only"] != r["answer"]]
        out["splits"][name] = {
            "train": len(train), "test": len(test), "train_designs": sorted({r["task"] for r in train}),
            "test_designs": sorted({r["task"] for r in test}), "shortcut_resistant": len(hard),
            "baselines": {
                k: sum(b[k] == r["answer"] for b, r in zip(rules, test)) for k in rules[0]
            },
            "baselines_shortcut_resistant": {
                k: sum(rules[i][k] == test[i]["answer"] for i in hard) for k in rules[0]
            },
        }
    return out


if __name__ == "__main__":
    import sys

    here = Path(sys.argv[1] if len(sys.argv) > 1 else "data/train.jsonl")
    print(json.dumps(manifest(load(fetch(here))), indent=1))
