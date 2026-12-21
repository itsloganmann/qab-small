"""Unit tests for tools/dedupe_inventory.py."""

import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.dedupe_inventory import inventory_stream

ROOT = Path(__file__).resolve().parents[1]


class TestDedupeInventory(unittest.TestCase):
    def test_counts_duplicates_and_shortfalls(self):
        rows = [json.dumps({"prompt": "What is H|psi>?"}) for _ in range(16)]
        rows.append(json.dumps({"prompt": "What is   H|psi>?\n"}))
        rows.append(json.dumps({"prompt": "Find energy for n=2"}))
        rows.append(json.dumps({"prompt": "Find energy for n=3"}))
        summary, hashes = inventory_stream(rows, field_path="prompt", targets=[2, 5])
        self.assertEqual(summary["total_rows"], 19)
        self.assertEqual(summary["matching_rows"], 19)
        self.assertEqual(summary["distinct_exact"], 4)
        self.assertEqual(summary["distinct_normalized_nfc"], 3)
        self.assertEqual(summary["distinct_number_masked"], 2)
        self.assertEqual(summary["duplicate_excess"], 16)
        self.assertEqual(summary["frequency_histogram"], {"1": 2, "17": 1})
        self.assertEqual(summary["shortfall_by_target"], {"2": 0, "5": 2})
        self.assertEqual(len(hashes), 3)

    def test_filters_and_messages_user_and_unresolved(self):
        rows = [
            json.dumps(
                {
                    "meta": {"subject": "Physics", "tags": ["Quantum Mechanics", "OpenQ"]},
                    "messages": [{"role": "user", "content": "Compute E_0."}],
                }
            ),
            json.dumps(
                {
                    "meta": {"subject": "Physics", "tags": ["Quantum Mechanics", "OpenQ"]},
                    "messages": [{"role": "assistant", "content": "No user turn."}],
                }
            ),
            json.dumps(
                {
                    "meta": {"subject": "Chemistry", "tags": ["OpenQ"]},
                    "messages": [{"role": "user", "content": "Ignored row."}],
                }
            ),
        ]
        summary, _ = inventory_stream(
            rows,
            field_path="messages:user",
            filters=[("meta.subject", "Physics"), ("meta.tags", "Quantum Mechanics")],
            targets=[3],
        )
        self.assertEqual(summary["total_rows"], 3)
        self.assertEqual(summary["matching_rows"], 2)
        self.assertEqual(summary["unresolved_rows"], 1)
        self.assertEqual(summary["distinct_normalized_nfc"], 1)
        self.assertEqual(summary["upper_bound_distinct"], 2)
        self.assertEqual(summary["shortfall_by_target"], {"3": 1})

    def test_unreadable_first_user_turn_never_counts_a_follow_up(self):
        first_turns = [
            {"role": "user"},
            {"role": "user", "content": None},
            {"role": "user", "content": "  "},
            {"role": "user", "content": [{"type": "image"}]},
            {"role": "user", "content": "Original question"},
        ]
        rows = [
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": "Instructions"},
                        first,
                        {"role": "assistant", "content": "Answer"},
                        {"role": "user", "content": "Please explain"},
                    ]
                }
            )
            for first in first_turns
        ]
        summary, hashes = inventory_stream(rows, field_path="messages:user")
        _, expected = inventory_stream([json.dumps({"prompt": "Original question"})])
        self.assertEqual(summary["unresolved_rows"], 4)
        self.assertEqual(summary["distinct_normalized_nfc"], 1)
        self.assertEqual(summary["duplicate_excess"], 0)
        self.assertEqual(hashes, expected)

    def test_non_object_rows_cannot_satisfy_a_field_filter(self):
        rows = [
            "null",
            "[]",
            json.dumps("Physics"),
            json.dumps({}),
            json.dumps({"subject": "Physics"}),
            json.dumps({"subject": "Physics", "prompt": "Measure the period"}),
        ]
        filtered, hashes = inventory_stream(rows, filters=[("subject", "Physics")], targets=[3])
        self.assertEqual(filtered["total_rows"], 6)
        self.assertEqual(filtered["matching_rows"], 2)
        self.assertEqual(filtered["unresolved_rows"], 1)
        self.assertEqual(filtered["upper_bound_distinct"], 2)
        self.assertEqual(filtered["shortfall_by_target"], {"3": 1})

        unfiltered, all_hashes = inventory_stream(rows)
        self.assertEqual(unfiltered["matching_rows"], 6)
        self.assertEqual(unfiltered["unresolved_rows"], 5)
        self.assertEqual(hashes, all_hashes)

    def test_cli_gzip_and_cross_file_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "vendor.jsonl.gz"
            p2 = Path(tmp) / "rqa.jsonl"
            with gzip.open(p1, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"prompt": "Shared  prompt"}) + "\n")
                fh.write(json.dumps({"prompt": "Vendor only"}) + "\n")
            p2.write_text(
                json.dumps({"prompt": "Shared prompt"})
                + "\n"
                + json.dumps({"prompt": "RQA only"})
                + "\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "dedupe_inventory.py"),
                    str(p1),
                    "--compare",
                    str(p2),
                    "--targets",
                    "2,10",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            data = json.loads(proc.stdout)
            self.assertEqual(data["distinct_normalized_nfc"], 2)
            self.assertEqual(data["compare"]["overlap_exact_normalized"], 1)
            self.assertEqual(data["shortfall_by_target"], {"2": 0, "10": 8})

    def compare(self, primary, secondary, *args):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "flat.jsonl"
            p2 = Path(tmp) / "chat.jsonl.gz"
            p1.write_text("".join(json.dumps(r) + "\n" for r in primary), encoding="utf-8")
            with gzip.open(p2, "wt", encoding="utf-8") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in secondary)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "dedupe_inventory.py"),
                 str(p1), "--compare", str(p2), *args],
                check=True, capture_output=True, text=True,
            )
            return json.loads(proc.stdout)

    def test_cross_schema_overlap_and_unreadable_followup(self):
        flat = [{"prompt": "Shared   prompt"}, {"prompt": "Follow up"}]
        chat = [
            {"messages": [{"role": "user", "content": "Shared prompt"}]},
            {"messages": [{"role": "user", "content": []},
                          {"role": "user", "content": "Follow up"}]},
        ]
        missing = self.compare(flat, chat)["compare"]
        self.assertEqual(missing["overlap_exact_normalized"], 0)
        self.assertEqual(missing["overlap_coverage"], "no_resolved_prompts_on_one_or_both_sides")
        primary_missing = self.compare([], chat, "--compare-field", "messages:user")["compare"]
        self.assertEqual(primary_missing["overlap_coverage"], missing["overlap_coverage"])
        matched = self.compare(flat, chat, "--compare-field", "messages:user")["compare"]
        self.assertEqual(matched["field"], "messages:user")
        self.assertEqual(matched["overlap_exact_normalized"], 1)
        self.assertEqual(matched["unresolved_rows"], 1)
        self.assertEqual(matched["overlap_coverage"], "some_unresolved")

    def test_comparison_filters_inherit_replace_or_clear(self):
        left = [{"subject": "Physics", "prompt": "X"}, {"subject": "Other", "prompt": "Y"}]
        right = [
            {"subject": "Physics", "prompt": "Y"},
            {"meta": {"tags": ["Physics"]}, "format": "Open", "prompt": "X"},
            {"meta": {"tags": ["Physics"]}, "format": "Choice", "prompt": "Y"},
        ]
        for flags, count, hits in [
            ([], 1, 0),
            (["--compare-filter", "meta.tags=Physics", "--compare-filter", "format=Open"], 1, 1),
            (["--compare-unfiltered"], 3, 1),
        ]:
            out = self.compare(left, right, "--filter", "subject=Physics", *flags)
            self.assertEqual(out["matching_rows"], 1)
            self.assertEqual(out["compare"]["matching_rows"], count)
            self.assertEqual(out["compare"]["overlap_exact_normalized"], hits)
            self.assertEqual(out["compare"]["overlap_coverage"], "all_matching_prompts_resolved")

    def test_comparison_options_require_a_second_file(self):
        for flags in [
            ["--compare-field", "messages:user"],
            ["--compare-filter", "subject=Physics"],
            ["--compare-unfiltered"],
            ["--compare", "b", "--compare-filter", "subject=P", "--compare-unfiltered"],
            ["--compare", "b", "--compare-field", "  "],
        ]:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "dedupe_inventory.py"), "a", *flags],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn("Traceback", proc.stderr)
            if "--compare" not in flags:
                self.assertIn("require --compare", proc.stderr)

    def test_qab_small_train_jsonl_has_1152_unique_prompts(self):
        train_path = ROOT / "train.jsonl"
        with train_path.open("r", encoding="utf-8") as fh:
            summary, _ = inventory_stream(fh, field_path="prompt", targets=[432, 1152, 1728])
        self.assertEqual(summary["total_rows"], 1152)
        self.assertEqual(summary["distinct_normalized_nfc"], 1152)
        self.assertEqual(summary["duplicate_excess"], 0)
        self.assertEqual(summary["shortfall_by_target"], {"432": 0, "1152": 0, "1728": 576})


if __name__ == "__main__":
    unittest.main()
