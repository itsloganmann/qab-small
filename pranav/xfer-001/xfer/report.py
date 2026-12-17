"""Score QAB-XFER-001 v0.1 from a job log. Applies the frozen pass rule in PROTOCOL.md."""

import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xfer.splits import baselines, fetch, load, split  # noqa: E402

MARGIN = 0.05
DRAWS = 10000


def records(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        at = line.find("XFER {")
        if at >= 0:
            out.append(json.loads(line[at + 5:]))
    return out


def group_bootstrap(groups: list[str], diff: list[float], seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean difference, resampling independent groups."""
    by = {}
    for g, d in zip(groups, diff):
        by.setdefault(g, []).append(d)
    keys = sorted(by)
    rng = random.Random(seed)
    means = []
    for _ in range(DRAWS):
        pick = [by[rng.choice(keys)] for _ in keys]
        flat = [d for block in pick for d in block]
        means.append(sum(flat) / len(flat))
    means.sort()
    return means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS) - 1]


def score(rows: list[dict], recs: list[dict]) -> dict:
    out = {}
    for name in sorted({r["split"] for r in recs if r["kind"] == "pred"}):
        _, test = split(rows, name)
        untuned = next(r for r in recs if r.get("split") == name and r["arm"] == "untuned")
        if "ids" in untuned:
            index = {r["id"]: r for r in test}
            test = [index[i] for i in untuned["ids"]]
        else:
            order = hashlib.sha256(",".join(r["id"] for r in test).encode()).hexdigest()
            assert order == untuned["ids_sha256"], f"{name}: test order differs from the job's"
        answers = [r["answer"] for r in test]
        hard = [i for i, r in enumerate(test) if baselines(r)["options_only"] != r["answer"]]
        groups = [r["group"] for r in test]
        arms = {}
        for rec in recs:
            if rec.get("split") != name or rec["kind"] != "pred":
                continue
            hits = [int(p == a) for p, a in zip(rec["preds"], answers)]
            arms.setdefault(rec["arm"], {})[rec["seed"]] = hits
        result = {"n": len(test), "shortcut_resistant": len(hard), "arms": {}, "seeds": []}
        for arm, seeds in arms.items():
            result["arms"][arm] = {
                str(s): {"all": sum(h), "resistant": sum(h[i] for i in hard)} for s, h in seeds.items()
            }
        common = sorted(set(arms.get("qab", {})) & set(arms.get("control", {})))
        for seed in common:
            q, c = arms["qab"][seed], arms["control"][seed]
            diff_all = [a - b for a, b in zip(q, c)]
            diff_hard = [diff_all[i] for i in hard]
            result["seeds"].append({
                "seed": seed,
                "gain_all": sum(diff_all) / len(diff_all),
                "ci_all": group_bootstrap(groups, diff_all, seed),
                "gain_resistant": sum(diff_hard) / len(diff_hard),
                "ci_resistant": group_bootstrap([groups[i] for i in hard], diff_hard, seed),
            })
        result["transfer"] = bool(common) and len(common) >= 3 and all(
            s["gain_all"] >= MARGIN and s["ci_all"][0] > 0 and s["ci_resistant"][0] > 0
            for s in result["seeds"]
        )
        out[name] = result
    return out


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[3] / "train.jsonl"
    rows = load(fetch(Path(sys.argv[2]) if len(sys.argv) > 2 else default))
    print(json.dumps(score(rows, records(Path(sys.argv[1]).read_text())), indent=1))
