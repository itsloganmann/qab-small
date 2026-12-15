"""Regression tests for the public training audit."""

from itertools import permutations
from unittest import TestCase

from check_shortcuts import KEYS, audit, costs, rows


class CheckShortcuts(TestCase):
    def test_counts(self):
        result = audit()
        for key, expected in [
            ("pulse", (448, 112, 235, 293, 378, 1495)),
            ("readout", (704, 88, 317, 301, 494, 1303)),
        ]:
            fields = "total hold medoid rehearsal matched other_hits".split()
            self.assertEqual(tuple(result[key][k] for k in fields), expected)
            self.assertEqual(result[key]["tie_count"], 0)
            self.assertEqual(result[key]["medoid"], result[key]["random_order"])

    def test_order(self):
        orders = list(permutations(range(5)))
        for _, _, _, window, _ in rows():
            options = [window["options"][key] for key in KEYS]
            scores = costs(options)
            selected = scores.index(min(scores))
            for order in orders:
                scores = costs([options[i] for i in order])
                self.assertEqual(order[scores.index(min(scores))], selected)
