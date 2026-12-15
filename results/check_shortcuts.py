"""Deterministic audit of published training labels. No fitting or eval answers."""

from collections import Counter, defaultdict
from fractions import Fraction
from json import loads
from math import erf, pi, sin, sqrt
from pathlib import Path

KEYS = ("hold", "a", "b", "c", "d")


def rows():
    for line in (Path(__file__).resolve().parents[1] / "train.jsonl").read_text().splitlines():
        row = loads(line)
        window, data = next(iter(loads(row["prompt"].splitlines()[-3])["windows"].items()))
        yield row["task"], window, row["group"], data, "ABCDE".index(row["answer"])


def rehearsal(option):
    if "correction" in option:
        return option["rehearsal_passes"]
    return sum(option["rehearsal_correct"])


def costs(options):
    # Medoid in the coordinates printed by the task, without any observations.
    vectors = [o["correction"] if "correction" in o else o["rule"] for o in options]
    return [sum(
        (x-y)**2 for v in vectors for x, y in zip(vectors[i], v)
    ) for i in range(5)]


def estimate(option, observed):
    # Apply the scoring convention stated in each published training prompt.
    if "correction" in option:
        x, y, z = [a+b for a, b in zip(option["correction"], observed["drive_residual_mean"])]
        x += pi
        radius = sqrt(x*x + y*y + z*z)
        return (x / radius * sin(radius / 2))**2 if radius else 0.0
    a, b, threshold = option["rule"]
    cov = observed["calibration_covariance"]
    scale = sqrt(2*(a*a*cov[0][0] + 2*a*b*cov[0][1] + b*b*cov[1][1]))
    p, q = [erf((a*i+b*j-threshold)/scale) for i, j in observed["calibration_means"]]
    return (2+q-p)/4


def best(options, score):
    return max(range(5), key=lambda i: score(options[i]))


def audit(by_design=False):
    cells = defaultdict(list)
    totals = defaultdict(Counter)
    for task, window, group, data, answer in rows():
        cells[task, window].append((group, data, answer))
    if len(cells) != 144:
        raise ValueError("Unexpected training design or window count")
    for (task, _), cell in cells.items():
        if len({g for g, _, _ in cell}) != 8 or len(cell) != 8:
            raise ValueError("Need eight independent group IDs per design and window")
        family = "pulse" if task.startswith("control-") else "readout"
        counts = totals[task if by_design else family]
        for group, data, answer in cell:
            options = [data["options"][key] for key in KEYS]
            def choose(observed):
                return best(options, lambda opt: estimate(opt, observed))
            counts["total"] += 1
            counts["hold"] += answer == 0
            distances = costs(options)
            winners = [i for i, d in enumerate(distances) if d <= min(distances) + 1e-10]
            is_medoid = distances.index(min(distances)) == answer
            counts["medoid"] += is_medoid
            counts["tie_count"] += len(winners) > 1
            counts["random_order"] += Fraction(int(answer in winners), len(winners))
            counts["rehearsal"] += best(options, rehearsal) == answer
            is_match = choose(data) == answer
            counts["matched"] += is_match
            counts["gained"] += is_match and not is_medoid
            counts["lost"] += is_medoid and not is_match
            counts["other_hits"] += sum(
                choose(other) == answer for g, other, _ in cell if g != group
            )
    return totals


if __name__ == "__main__":
    result = audit()
    for family, c in sorted(result.items()):
        print(family, dict(c))
        print("Random tie accuracy", format(float(c["random_order"])/c["total"], ".2%"))
        print("Swapped accuracy", format(c["other_hits"]/(7*c["total"]), ".2%"))
