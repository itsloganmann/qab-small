"""Recheck the ranking and the override counts independently on training prompts."""
from collections import Counter, defaultdict
from itertools import permutations
from json import loads
from math import hypot, pi, sin, sqrt
from pathlib import Path
from statistics import NormalDist, median
from unittest import TestCase

from decision_audit import decide, summarize, symmetric


def rescore(action, sample):
    if "rule" in action:
        x, y, cut = action["rule"]
        cov = sample["calibration_covariance"]
        variance = sum(u * cov[i][j] * v for i, u in enumerate([x, y])
                       for j, v in enumerate([x, y]))
        low, high = [NormalDist(x*a + y*b, sqrt(variance)).cdf(cut)
                     for a, b in sample["calibration_means"]]
        return (low + (1-high))/2, sum(action["rehearsal_correct"])
    offsets = sample["drive_residual_mean"]
    x, y, z = [offsets[i] + step for i, step in enumerate(action["correction"])]
    x += pi
    length = hypot(x, y, z)
    return (4*x*x*sin(length/2)**2/length**2 + 2)/6, action["rehearsal_passes"]


class TestAudit(TestCase):
    def test_ties(self):
        self.assertEqual(decide([2, 3, 3, 0, 0], [5, 1, 1, 7, 7]), ([1, 2, 0, 3, 4], 1, 0))
        self.assertEqual(decide([2, 3, 1, 0, 0], [5, 1, 1, 7, 7])[1], 0)

    def test_symmetry(self):
        for delta, expected in [(0, True), (0.00002, True), (0.00003, False)]:
            for points in permutations([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, delta]]):
                self.assertEqual(symmetric(points), expected)
        with self.assertRaises(ValueError):
            symmetric([])

    def test_independent_counts(self):
        checks = defaultdict(Counter)
        gaps = defaultdict(list)
        for line in (Path(__file__).resolve().parents[1] / "train.jsonl").read_text().splitlines():
            record = loads(line)
            task = record["task"]
            sample, = loads(record["prompt"].splitlines()[-3])["windows"].values()
            scores = [rescore(sample["options"][k], sample)
                      for k in ("hold", "a", "b", "c", "d")]
            correct = ord(record["answer"]) - 65
            ordered = sorted(range(5), key=lambda i: -scores[i][0])
            first, second = ordered[:2]
            winner = max(ordered[:2], key=lambda i: scores[i][1])
            c = checks[task]
            c["rank" + str(1+ordered.index(correct))] += 1
            c["gain"] += winner == correct != first
            c["loss"] += first == correct != winner
            gaps[task].append((scores[first][0]-scores[second][0], first != correct))
        output = dict(summarize())
        self.assertEqual(set(checks), set(output))
        for task, c in checks.items():
            split = median(g for g, _ in gaps[task])
            for gap, missed in gaps[task]:
                self.assertNotEqual(gap, split)
                c["small" if gap < split else "large"] += missed
            for key in "rank1 rank2 rank3 rank4 rank5 small large gain loss".split():
                self.assertEqual(output[task][key], c[key], (task, key))
            self.assertEqual(output[task]["symmetric"], 64 if task.startswith("readout") else 0)
        counts = sum(output.values(), Counter())
        self.assertEqual([counts[k] for k in "rank1 rank2 small gain loss".split()],
                         [872, 217, 204, 98, 217])
