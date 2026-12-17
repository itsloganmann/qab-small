import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xfer import report  # noqa: E402
from xfer.control import convert  # noqa: E402
from xfer.splits import baselines, fetch, load, manifest, split  # noqa: E402

ROWS = load(fetch(ROOT.parents[1] / "train.jsonl"))  # repo copy, checked against the digest


def test_splits_are_disjoint_and_frozen():
    sizes = {name: tuple(len(s) for s in split(ROWS, name)) for name in ("X", "D")}
    assert sizes == {"X": (448, 704), "D": (960, 192)}
    for name in ("X", "D"):
        train, test = split(ROWS, name)
        assert not {r["task"] for r in train} & {r["task"] for r in test}


def test_baselines_match_published_audit():
    m = manifest(ROWS)["splits"]["X"]["baselines"]
    assert (m["options_only"], m["calibration"], m["hold"]) == (317, 494, 88)


def test_options_only_scores_zero_on_resistant_subset():
    _, test = split(ROWS, "X")
    hard = [r for r in test if baselines(r)["options_only"] != r["answer"]]
    assert len(hard) == 387 and not any(baselines(r)["options_only"] == r["answer"] for r in hard)


def test_control_conversion_strips_format_lines():
    row = {
        "metadata": {"subtopic": "Quantum Mechanics"},
        "messages": [
            {"role": "user", "content": "Pick one.\n\nWhat is a qubit?\nA) x\nB) y\nC) z\nD) w"
             "\n\nConclude your response with the answer."},
            {"role": "assistant", "content": "Reasoning.\n\nAnswer: C\nConfidence: 90%"},
        ],
    }
    out = convert(row)
    assert out["answer"] == "C" and "Conclude" not in out["prompt"] and "D) w" in out["prompt"]
    row["metadata"]["subtopic"] = "Genetics"
    assert convert(row) is None


def _log(preds_by_arm, name="D"):
    _, test = split(ROWS, name)
    ids = [r["id"] for r in test]
    lines = [f"XFER {json.dumps({'kind': 'pred', 'split': name, 'arm': 'untuned', 'seed': 0, 'ids': ids, 'preds': preds_by_arm('untuned', 0, test)})}"]
    for seed in (1, 2, 3):
        for arm in ("qab", "control"):
            rec = {"kind": "pred", "split": name, "arm": arm, "seed": seed, "preds": preds_by_arm(arm, seed, test)}
            lines.append("2026 time XFER " + json.dumps(rec))
    return "\n".join(lines)


def test_report_passes_only_with_a_clear_gain():
    def oracle_qab(arm, seed, test):
        if arm == "qab":
            return "".join(r["answer"] for r in test)
        return "".join(baselines(r)["options_only"] for r in test)

    def tie(arm, seed, test):
        return "".join(baselines(r)["calibration"] for r in test)

    assert report.score(ROWS, report.records(_log(oracle_qab)))["D"]["transfer"] is True
    assert report.score(ROWS, report.records(_log(tie)))["D"]["transfer"] is False
