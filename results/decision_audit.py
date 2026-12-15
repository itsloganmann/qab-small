"""Compare rankings on published training rows. Never read evaluation answers."""
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from check_shortcuts import KEYS, estimate, rehearsal, rows

TRAIN_SHA = "05a20d3ca19c34587cc8dc969d431822061fb5ed0fc57599e9e4d871ef804f5d"


def symmetric(vectors):
    """Two pair sums agree to within rounding four coordinates to five places."""
    if len(vectors) != 4 or any(len(v) != 3 for v in vectors):
        raise ValueError("expected four 3-vectors")
    points = [tuple(Decimal(str(x)) for x in v) for v in vectors]
    for i, j, k in ((1, 2, 3), (2, 1, 3), (3, 1, 2)):
        if all(abs(a + b - c - d) <= Decimal("0.00002")
               for a, b, c, d in zip(points[0], points[i], points[j], points[k])):
            return True
    return False


def decide(scores, counts):
    order = sorted(range(5), key=lambda i: -scores[i])
    first, second = order[:2]
    chosen = second if counts[second] > counts[first] else first
    return order, chosen, scores[first] - scores[second]


def summarize():
    if sha256((Path(__file__).resolve().parents[1] / "train.jsonl").read_bytes()).hexdigest() != TRAIN_SHA:
        raise ValueError("train.jsonl changed")
    designs = defaultdict(list)
    for task, window, group, data, answer in rows():
        options = [data["options"][key] for key in KEYS]
        ranking, chosen, gap = decide([estimate(o, data) for o in options],
                                      [rehearsal(o) for o in options])
        key = "correction" if "correction" in options[0] else "rule"
        shape = symmetric([o[key] for o in options[1:]])
        designs[task].append((gap, group, window, ranking.index(answer), chosen == answer, shape))
    if len(designs) != 18:
        raise ValueError("expected 18 designs")
    for task, cases in sorted(designs.items()):
        if len(cases) != 64:
            raise ValueError("expected 64 decisions per design")
        cases.sort()
        c = Counter()
        c["split_tied"] = int(cases[31][0] == cases[32][0])
        for i, (gap, _, _, rank, hit, shape) in enumerate(cases):
            c["rows"] += 1
            c["rank" + str(rank + 1)] += 1
            c["gain"] += hit and rank > 0
            c["loss"] += not hit and rank == 0
            c["small" if i < 32 else "large"] += rank > 0
            c["tied"] += gap == 0
            c["symmetric"] += shape
        yield task, c


FIELDS = "rows rank1 rank2 rank3 rank4 rank5 small large gain loss symmetric tied split_tied".split()


def report():
    totals = defaultdict(Counter)
    yield "design," + ",".join(FIELDS)
    for task, c in summarize():
        totals[task.split("-")[0]].update(c)
        yield task + "," + ",".join(str(c[k]) for k in FIELDS)
    for task, c in sorted(totals.items()):
        yield task + "," + ",".join(str(c[k]) for k in FIELDS)


if __name__ == "__main__":
    print("\n".join(report()))
