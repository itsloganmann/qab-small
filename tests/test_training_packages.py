"""Cross-check each Harbor practice package against train.jsonl, offline."""

import json
import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


class TrainingPackages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = {}
        with (ROOT / "train.jsonl").open(encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line, object_pairs_hook=unique_keys)
                cls.training.setdefault(row["task"], []).append(row)

    def test_public_inputs_and_keys(self):
        tasks = ROOT / "tasks"
        self.assertEqual(len(self.training), 18)
        self.assertEqual(
            {p.name for p in tasks.iterdir() if p.is_dir()}, set(self.training)
        )
        for name, rows in self.training.items():
            with self.subTest(task=name):
                task = tasks / name
                expected = {r["id"]: r["answer"] for r in rows}
                self.assertEqual(len(rows), 64)
                self.assertEqual(len(expected), len(rows))
                observations = json.loads(
                    (task / "environment/observations.json").read_bytes(),
                    object_pairs_hook=unique_keys,
                )
                # Order is irrelevant. Each decision must appear exactly once
                # and the agent must see only the ID and the original prompt.
                self.assertEqual(len(observations), len(rows))
                self.assertEqual(
                    {r["id"]: r for r in observations},
                    {r["id"]: {"id": r["id"], "prompt": r["prompt"]} for r in rows},
                )
                for path in ("tests/reference.json", "solution/answer.json"):
                    with self.subTest(path=path):
                        self.assertEqual(
                            json.loads(
                                (task / path).read_bytes(),
                                object_pairs_hook=unique_keys,
                            ),
                            expected,
                        )

    def test_verifier_boundary(self):
        for name, rows in self.training.items():
            with self.subTest(task=name):
                task = ROOT / "tasks" / name
                verifier = runpy.run_path(str(task / "tests/verify.py"))
                answers = json.loads(
                    (task / "solution/answer.json").read_bytes(),
                    object_pairs_hook=unique_keys,
                )
                key = {r["id"]: r["answer"] for r in rows}
                reward = verifier["reward"]
                self.assertEqual(reward(answers, key), 1.0)
                uid = rows[0]["id"]
                wrong = "A" if answers[uid] != "A" else "B"
                self.assertEqual(reward({**answers, uid: wrong}, key), 63 / 64)
                self.assertEqual(reward({**answers, uid: "?"}, key), 0.0)
                self.assertEqual(reward({**answers, "extra": "A"}, key), 0.0)
                incomplete = answers.copy()
                del incomplete[uid]
                self.assertEqual(reward(incomplete, key), 0.0)
