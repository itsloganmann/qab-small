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

    def test_designs_reconcile(self):
        designs = audit(by_design=True)
        self.assertEqual(len(designs), 18)
        families = audit()
        for key, c in designs.items():
            self.assertEqual(c["total"], 64)
            self.assertEqual(c["matched"] - c["medoid"], c["gained"] - c["lost"])
            self.assertGreater(c["medoid"] * 5, c["total"])
            self.assertGreater(c["matched"], max(c["medoid"], c["rehearsal"]))
            self.assertGreater(c["matched"] * 7, c["other_hits"])
        for family, total in families.items():
            members = [c for t, c in designs.items()
                       if t.startswith("control-" if family == "pulse" else "readout-")]
            for field in total:
                self.assertEqual(sum(c[field] for c in members), total[field])
        self.assertEqual(sum(c["gained"] for c in designs.values()), 445)
        self.assertEqual(sum(c["lost"] for c in designs.values()), 125)
