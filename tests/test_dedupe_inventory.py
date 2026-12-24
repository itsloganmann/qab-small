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
    def test_typography_groups_report_only_new_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl.gz"
            values = ["250 mV", "250 mV", "x − 3", "x - 3", "x − 3", "ca\u00adfé", "A\u2060 B", "3 m", "x²"]
            left.write_text("".join(json.dumps({"prompt": t}) + "\n" for t in values))
            with gzip.open(right, "wt") as f:
                for t in ["250 m\u200bV", "250 m\ufeffV", "250 m\u200bV", "x − 3", "cafe\u0301", "A B", "3 M", "x2"]:
                    f.write(json.dumps({"messages": [{"role": "user", "content": t}]}) + "\n")
            cmd = [sys.executable, str(ROOT / "tools/dedupe_inventory.py"), str(left),
                   "--compare", str(right), "--compare-field", "messages:user"]
            previous = json.loads(subprocess.check_output(cmd))
            result = json.loads(subprocess.check_output(cmd + ["--check-typography"]))
            self.assertEqual(result["compare"]["overlap_exact_normalized"], 1)
            self.assertEqual(result.pop("typography_variant_groups"), 1)
            self.assertEqual(result["compare"].pop("typography_variant_groups"), 1)
            self.assertEqual(result["compare"].pop("overlap_only_after_typography"), 3)
            for part in (result, result["compare"]):
                self.assertEqual(part.pop("empty_after_typography"), 0)
            self.assertEqual(result, previous)

    def test_typography_preserves_signs_and_ignores_empty_and_filtered_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            with path.open("w") as f:
                for t in ["−3", "-3", "3", "+3", "\u200b", "\u2060", "a b", "café", "ca\u00adfe\u0301"]:
                    f.write(json.dumps({"keep": 1, "prompt": t}) + "\n")
                f.write(json.dumps({"keep": 0, "prompt": "a \u200b b"}) + "\n")
            cmd = [sys.executable, str(ROOT / "tools/dedupe_inventory.py"), str(path),
                   "--filter", "keep=1", "--check-typography"]
            result = json.loads(subprocess.check_output(cmd))
            self.assertEqual(result["matching_rows"], 9)
            self.assertEqual(result["typography_variant_groups"], 2)
            self.assertEqual(result["empty_after_typography"], 2)

    def test_wrapped_prompts_need_no_bare_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a.jsonl", root / "b.jsonl"
            guide_args = []
            for name, value in [("pre", "Explain."), ("pre", "Think."), ("end", "Round."), ("end", "Box.")]:
                guide = root / value.rstrip(".")
                guide.write_text(value, encoding="utf-8")
                guide_args.extend(["--check-preamble" if name == "pre" else "--check-ending", str(guide)])
            def write(path, rows):
                path.write_text("".join(json.dumps({"prompt": row}) + "\n" for row in rows), encoding="utf-8")
            write(a, ["Explain. A Round.", "Explain. B", "Explain. C", "Explain.  C",
                      "D Round.", "D Box.", "Think. G", "Think. G ", "Explain. X", "Explain. Round."])
            write(b, ["Think. A Box.", "B Round.", "Explain. C", "D Round.",
                      "E", "Explain. G", "Think. G", "Think.X", "Think. Box."])
            cmd = [sys.executable, str(ROOT / "tools/dedupe_inventory.py")]
            for left, right, counts in [(a, b, (1, 1)), (b, a, (1, 1))]:
                args = cmd + [str(left), "--compare", str(right)] + guide_args
                base = json.loads(subprocess.check_output(args))
                self.assertEqual(base["compare"]["overlap_across_preamble"], 0)
                self.assertEqual(base["compare"]["overlap_across_ending"], 0)
                got = json.loads(subprocess.check_output(args + ["--check-wrapped"]))
                self.assertEqual(got.pop("wrapped_pairs"), counts[0])
                self.assertEqual(got["compare"].pop("wrapped_pairs"), counts[1])
                # A (both ends), B (opposite ends), D and G (one shared original plus one variant).
                self.assertEqual(got["compare"].pop("overlap_across_wrappers"), 4)
                self.assertEqual(got, base)
            single = json.loads(subprocess.check_output(cmd + [str(a), "--check-wrapped"] + guide_args))
            self.assertEqual(single["wrapped_pairs"], 1)
            bad = subprocess.run(cmd + [str(a), "--check-wrapped"], capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(b"requires --check-preamble or --check-ending", bad.stderr)

    def test_preamble_check_preserves_counts_and_reports_hidden_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix, left, right = (root / name for name in ("guide.txt", "left.jsonl", "right.jsonl.gz"))
            prefix.write_text("Answer in\nmetres.\n", encoding="utf-8")
            left.write_text("".join(json.dumps({"prompt": question}) + "\n" for question in (
                "Length 5?", "Answer in metres. Length 5?", "Answer in metres. Length 5?",
                "Answer in metres.\nLength 6?", "Length 8?", "Answer in metres.",
                "Answer in metres.Length 9?", "Before Answer in metres. Length 10?",
            )), encoding="utf-8")
            with gzip.open(right, "wt", encoding="utf-8") as out:
                for q in ("Length 6?", "Answer in metres.\tLength 8?", "Length 9?",
                          "Length 10?", "Answer in metres. Length 5?", "Length 7?", None):
                    out.write(json.dumps({"messages": [{"role": "user", "content": q}]}) + "\n")
            cmd = [sys.executable, str(ROOT / "tools/dedupe_inventory.py"), str(left),
                   "--compare", str(right), "--compare-field", "messages:user", "--compare-templates"]
            old = json.loads(subprocess.check_output(cmd, text=True))
            self.assertEqual(old["compare"]["overlap_exact_normalized"], 1)
            output = subprocess.check_output(cmd + ["--check-preamble", str(prefix)], text=True)
            self.assertNotIn("metres", output)
            got = json.loads(output)
            self.assertEqual(got.pop("preamble_pairs"), 1)
            self.assertEqual(got["compare"].pop("preamble_pairs"), 0)
            self.assertEqual(got["compare"].pop("overlap_across_preamble"), 3)
            self.assertEqual(got, old)
            single = json.loads(subprocess.check_output(cmd[:3] + ["--check-preamble", str(prefix)]))
            self.assertEqual(single["preamble_pairs"], 1)

    def test_repeated_preamble_checks_count_each_body_once_in_both_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "first", root / "second"
            first.write_text("Round.\n", encoding="utf-8")
            second.write_text("Round. Use SI.", encoding="utf-8")
            left, right = root / "left", root / "right"
            for path, prompts in (
                (left, ["A", "Round. A", "Round. Use SI. A", "Round. B", "C", "Round. D", "D"]),
                (right, ["B", "Round. Use SI. C", "Round. Use SI. A", "Round. Use SI. B"]),
            ):
                path.write_text("".join(json.dumps({"prompt": s}) + "\n" for s in prompts),
                                encoding="utf-8")
            cmd = [sys.executable, str(ROOT / "tools/dedupe_inventory.py"), str(left),
                   "--compare", str(right)]
            original = json.loads(subprocess.check_output(cmd))
            for guides in ((first, second), (second, first, first)):
                args = [arg for guide in guides for arg in ("--check-preamble", str(guide))]
                got = json.loads(subprocess.check_output(cmd + args))
                self.assertEqual(got.pop("preamble_pairs"), 2)  # A and D
                self.assertEqual(got["compare"].pop("preamble_pairs"), 1)  # B
                self.assertEqual(got["compare"].pop("overlap_across_preamble"), 3)  # A, B, C
                self.assertEqual(got, original)
            first.write_text("  ", encoding="utf-8")
            run = subprocess.run(cmd + ["--check-preamble", str(first),
                                        "--check-preamble", str(second)], capture_output=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn(b"preamble must contain text", run.stderr)

    def test_ending_alone_or_with_preamble_is_checked_in_both_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left, right = root / "a", root / "b"
            for path, prompts in (
                (left, ["A", "A In SI.", "Start. A Round.", "B", "C In SI.", "Start. D Round.",
                        "E", "F", "G", "Start.", "Start. In SI.", "H", "H In SI. Round."]),
                (right, ["A Round.", "Start. B In SI.", "C", "D", "D Round.",
                         "EIn SI.", "F In SI. later", "G In SI.!", "H"]),
            ):
                path.write_text("".join(json.dumps({"prompt": s}) + "\n" for s in prompts),
                                encoding="utf-8")
            start, first, second = root / "start", root / "first", root / "second"
            start.write_text("Start.", encoding="utf-8")
            first.write_text("In\n SI. ", encoding="utf-8")
            second.write_text("Round.", encoding="utf-8")
            base = [sys.executable, str(ROOT / "tools/dedupe_inventory.py"), str(left)]
            cmd = base + ["--compare", str(right)]
            prefix = ["--check-preamble", str(start)]
            ends = ["--check-ending", str(first), "--check-ending", str(second)]
            plain = json.loads(subprocess.check_output(cmd + ends))
            self.assertEqual(plain["compare"]["overlap_across_ending"], 2)  # A and C
            got = json.loads(subprocess.check_output(cmd + prefix + ends + ends))
            self.assertEqual(got.pop("ending_pairs"), 2)  # A and Start.
            self.assertEqual(got["compare"].pop("ending_pairs"), 1)  # D
            self.assertEqual(got["compare"].pop("overlap_across_ending"), 4)  # A, B, C, D
            self.assertEqual(got, json.loads(subprocess.check_output(cmd + prefix)))
            single = json.loads(subprocess.check_output(base + ends))
            self.assertEqual(single["ending_pairs"], 2)
            self.assertNotIn("preamble_pairs", single)
            for invalid in (b"", b" \n", b"\xff"):
                first.write_bytes(invalid)
                run = subprocess.run(base + ends, capture_output=True)
                self.assertEqual(run.returncode, 2)
                self.assertIn(b"ending", run.stderr)

    def test_preamble_cannot_be_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty"
            path.write_text(" \n\t", encoding="utf-8")
            run = subprocess.run([sys.executable, str(ROOT / "tools/dedupe_inventory.py"),
                                  str(path), "--check-preamble", str(path)], capture_output=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b"preamble must contain text", run.stderr)

    def test_duplicate_object_members_cannot_change_the_sample(self):
        for row in (
            '{"prompt":"shared","prompt":"other"}',
            '{"meta":{"topic":"included","topic":"excluded"},"prompt":"shared"}',
            '{"messages":[{"role":"user","content":"shared","content":"other"}]}',
            r'{"prompt":"shared","pr\u006fmpt":"other"}',
        ):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "duplicate JSON key on line 3"):
                inventory_stream(['{"prompt":"shared"}', '', row], filters=[("meta.topic", "included")])

    def test_duplicate_in_compressed_comparison_cannot_report_zero_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "train.jsonl"
            other = Path(tmp) / "other.jsonl.gz"
            primary.write_text('{"prompt":"shared"}\n', encoding="utf-8")
            with gzip.open(other, "wt", encoding="utf-8") as handle:
                handle.write('{"prompt":"shared","prompt":"private content"}\n')
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/dedupe_inventory.py"), str(primary),
                 "--compare", str(other)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("duplicate JSON key on line 1", result.stderr)
            self.assertNotIn("private content", result.stderr)

    def test_repeated_fields_in_separate_messages_are_valid(self):
        row = {"messages": [{"role": "user", "content": "shared"},
                            {"role": "assistant", "content": "ok"}]}
        summary, _ = inventory_stream([json.dumps(row)], field_path="messages:user")
        self.assertEqual(summary["distinct_exact"], 1)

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

    def test_masking_and_guide_removal_together(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix, suffix = Path(folder) / "prefix", Path(folder) / "suffix"
            prefix.write_text("Estimate.", encoding="utf-8")
            suffix.write_text("Use SI.", encoding="utf-8")
            guides = ("--check-preamble", str(prefix), "--check-ending", str(suffix))
            left = [{"prompt": s} for s in ("Estimate. Wait 3 ms", "Estimate. Wait 4 ms",
                                            "Area 5 cm^2", "Estimate. Field 3 mT Use SI.")]
            right = [{"prompt": s} for s in ("Wait 8 ms Use SI.", "Area 8 cm^3 Use SI.",
                                             "Field 9 mT", "Field 9 mT")]
            metric = "overlap_only_after_unwrapping_and_masking"
            for a, b in ((left, right), (right, left)):
                for flag in ("--check-wrapped", "--compare-templates"):
                    self.assertNotIn(metric, self.compare(a, b, *guides, flag)["compare"])
                both = self.compare(a, b, *guides, "--check-wrapped", "--compare-templates")
                self.assertEqual(both["compare"]["overlap_number_masked"], 0)
                self.assertEqual(both["compare"]["overlap_across_wrappers"], 0)
                self.assertEqual(both["compare"][metric], 2)
                self.assertNotIn("Field 9", json.dumps(both))

    def test_combined_check_excludes_templates_already_matched_either_way(self):
        with tempfile.TemporaryDirectory() as folder:
            guide = Path(folder) / "guide"
            guide.write_text("Estimate.", encoding="utf-8")
            args = ("--check-preamble", str(guide), "--check-wrapped", "--compare-templates")
            left = [{"prompt": "Estimate. Wait 1 ms"}, {"prompt": "Estimate. Field 1 mT"}]
            right = [{"prompt": s} for s in ("Wait 1 ms", "Wait 2 ms", "Field 2 mT",
                                             "Estimate. Field 3 mT")]
            for a, b in ((left, right), (right, left)):
                result = self.compare(a, b, *args)["compare"]
                self.assertEqual(result["overlap_only_after_unwrapping_and_masking"], 0)

    def test_combined_check_only_uses_selected_first_questions(self):
        with tempfile.TemporaryDirectory() as folder:
            guide = Path(folder) / "guide"
            guide.write_text("Estimate.", encoding="utf-8")
            args = ("--check-preamble", str(guide), "--check-wrapped", "--compare-templates",
                    "--compare-field", "messages:user", "--compare-filter", "kind=train")
            left = [{"prompt": "Estimate. Wait 3 ms"}]
            match = {"role": "user", "content": "Wait 8 ms"}
            right = [
                {"kind": "other", "messages": [match]},
                {"kind": "train", "messages": [{"role": "user", "content": None}, match]},
            ]
            metric = "overlap_only_after_unwrapping_and_masking"
            self.assertEqual(self.compare(left, right, *args)["compare"][metric], 0)
            right.append({"kind": "train", "messages": [match]})
            self.assertEqual(self.compare(left, right, *args)["compare"][metric], 1)

    def test_shared_templates_count_groups_instead_of_pairs(self):
        left = [{"prompt": q} for q in ("Add 1", "Add 2", "Add 3", "Scale 0.6", "Scale 0.6")]
        right = [{"prompt": q} for q in ("Add 1", "Add 2", "Add 4", "Scale 1e-3", "Scale 5")]
        default = self.compare(left, right)["compare"]
        self.assertNotIn("overlap_number_masked", default)
        self.assertNotIn("overlap_only_after_number_masking", default)
        for a, b in ((left, right), (right, left)):
            comp = self.compare(a, b, "--compare-templates")["compare"]
            self.assertEqual(comp["overlap_exact_normalized"], 2)
            self.assertEqual(comp["overlap_number_masked"], 2)
            self.assertEqual(comp["overlap_only_after_number_masking"], 1)

    def test_template_comparison_respects_filters_and_missing_first_message(self):
        left = [{"prompt": p} for p in ("Time 10", "Rate 20", "Flux 30")]
        right = [
            {"tag": "A", "messages": [{"role": "user", "content": "Time 15"}]},
            {"tag": "B", "messages": [{"role": "user", "content": "Rate 22"}]},
            {"tag": "A", "messages": [{"role": "user", "content": None},
                                     {"role": "user", "content": "Flux 39"}]},
        ]
        flags = ("--compare-field", "messages:user", "--compare-filter", "tag=A", "--compare-templates")
        comp = self.compare(left, right, *flags)["compare"]
        self.assertEqual(comp["overlap_coverage"], "some_unresolved")
        self.assertEqual(comp["overlap_exact_normalized"], 0)
        self.assertEqual(comp["overlap_number_masked"], 1)
        self.assertEqual(comp["overlap_only_after_number_masking"], 1)
        empty = self.compare(left, [], *flags)["compare"]
        self.assertEqual(empty["overlap_coverage"], "no_resolved_prompts_on_one_or_both_sides")
        self.assertEqual(empty["overlap_number_masked"], 0)
        self.assertEqual(empty["overlap_only_after_number_masking"], 0)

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

    def test_prefix_variation_counts_questions_without_changing_overlap(self):
        metres = {"role": "system", "content": "Use metres"}
        km = {"role": "system", "content": "Use kilometres"}
        question = {"role": "user", "content": "Find R"}
        rows = [
            {"messages": [metres, question]},
            {"messages": [km, {"role": "user", "content": " Find  R "}]},
            {"messages": [question]},
            {"messages": [km, {"role": "user", "content": None}, question]},
            {"messages": [metres, {"role": "user", "content": "Find T"}]},
        ]
        result = self.compare([{"prompt": "Find R"}], rows, "--compare-field", "messages:user")
        self.assertNotIn("chat_context", result)
        other = result["compare"]
        self.assertEqual(other["distinct_normalized_nfc"], 2)
        self.assertEqual(other["unresolved_rows"], 1)
        self.assertEqual(other["overlap_exact_normalized"], 1)
        self.assertEqual(other["chat_context"], {
            "resolved_rows_with_prefix": 3,
            "normalized_prompts_with_varying_prefix": 1,
        })
        self.assertNotIn("overlap_with_varying_prefix", other)
        for text in ("Find R", "metres", "kilometres"):
            self.assertNotIn(text, json.dumps(result))

    def test_prefix_comparison_ignores_answers_key_order_and_filtered_rows(self):
        first = {"role": "system", "content": "Units"}
        second = {"role": "developer", "content": "Units"}

        def chat(prefix, text, answer, keep=True):
            return {"keep": keep, "messages": [
                *prefix, {"role": "user", "content": text},
                {"role": "assistant", "content": answer},
            ]}

        a = chat([first], "λ", "one")
        b = chat([dict(reversed(list(first.items())))], "λ", "two")
        left = [a, b, chat([second], "λ", "three", False),
                chat([], "Café", "four"), chat([first], "R", "five")]
        right = [b, chat([first], "Cafe\u0301", "six"), chat([second], "R", "seven"),
                 chat([], "Y", "eight"), chat([first], "Y", "nine")]
        result = self.compare(left, right, "--field", "messages:user", "--filter", "keep=True")
        self.assertEqual(result["chat_context"]["normalized_prompts_with_varying_prefix"], 0)
        other = result["compare"]
        self.assertEqual(other["chat_context"]["normalized_prompts_with_varying_prefix"], 1)
        self.assertEqual(other["overlap_exact_normalized"], 3)
        self.assertEqual(other["overlap_with_varying_prefix"], 2)

    def test_prefix_variation_in_either_file_counts_shared_question_once(self):
        q = {"role": "user", "content": "A"}
        first = {"role": "system", "content": "One"}
        second = {"role": "system", "content": "Two"}
        a = {"messages": [first, second, q]}
        b = {"messages": [second, first, q]}
        for left, right in [([a], [a, b]), ([a, b], [a]), ([a, b], [b, a])]:
            out = self.compare(left, right, "--field", "messages:user")
            self.assertEqual(out["compare"]["overlap_with_varying_prefix"], 1)

    def test_tools_distinguish_identical_chats_without_changing_prefix_counts(self):
        def chat(tools, answer="1"):
            return {"messages": [{"role": "user", "content": "Distance?"},
                                 {"role": "assistant", "content": answer}], "tools": tools}

        first = chat([{"type": "function", "name": "distance_helper"}])
        second = chat([{"name": "distance_helper", "type": "function"}], "2")
        args = ("--field", "messages:user")
        old = self.compare([first], [chat([])], *args)
        self.assertNotIn("normalized_prompts_with_varying_tools", old)
        self.assertNotIn("overlap_with_varying_tools", old["compare"])
        result = self.compare([first, second], [chat([])], *args, "--check-tools")
        self.assertEqual(result["normalized_prompts_with_varying_tools"], 0)
        self.assertEqual(result["compare"]["overlap_exact_normalized"], 1)
        self.assertEqual(result["compare"]["overlap_with_varying_prefix"], 0)
        self.assertEqual(result["compare"]["overlap_with_varying_tools"], 1)
        self.assertNotIn("distance_helper", json.dumps(result))

    def test_tool_messages_are_separate_from_declarations_and_prompt_identity(self):
        question = {"role": "user", "content": "Length?"}
        result = {"role": "tool", "content": "result never printed"}
        calls = {"role": "assistant", "tool_calls": [{"id": "pending"}]}
        plain = {"messages": [question, calls]}
        traced = {"messages": [question, calls, result, result]}
        left = [plain, traced, dict(traced, tools=[]), dict(traced, tools=None)]
        right = [dict(traced, tools=[{"name": "ruler"}]), plain]
        args = ("--field", "messages:user")
        self.assertNotIn("first_turn_tool_messages", self.compare(left, right, *args))
        out = self.compare(left, right, *args, "--check-tools")
        self.assertEqual(out["first_turn_tool_messages"], {
            "rows": 3, "rows_without_declarations": 3, "prompts_without_declarations": 1,
        })
        self.assertEqual(out["compare"]["first_turn_tool_messages"], {
            "rows": 1, "rows_without_declarations": 0, "prompts_without_declarations": 0,
        })
        self.assertEqual(out["distinct_normalized_nfc"], 1)
        self.assertEqual(out["normalized_prompts_with_varying_tools"], 0)
        self.assertEqual(out["compare"]["overlap_exact_normalized"], 1)
        self.assertNotIn("result never printed", json.dumps(out))

    def test_tool_messages_only_in_resolved_filtered_first_turns(self):
        q = {"role": "user", "content": "Question"}
        result = {"role": "tool", "content": "1"}
        rows = [
            {"keep": True, "messages": [result, q, None, q, result]},
            {"keep": True, "messages": [dict(q, content=[]), result]},
            {"keep": False, "messages": [q, result]},
        ]
        out = self.compare([{"prompt": "Question", "keep": True}], rows, "--filter", "keep=True",
                           "--compare-field", "messages:user", "--check-tools")
        self.assertNotIn("first_turn_tool_messages", out)
        self.assertEqual(out["compare"]["unresolved_rows"], 1)
        self.assertEqual(out["compare"]["first_turn_tool_messages"]["rows"], 0)

    def test_combined_context_counts_each_question_once(self):
        def chat(q, prefix=False, tools=False):
            guide = [{"role": "system", "content": "Use metres."}] if prefix else []
            return {"messages": guide + [{"role": "user", "content": q}],
                    "tools": [{"name": "convert"}] if tools else []}

        plain = [chat(q) for q in ("both", "guide", "tools", "same")]
        changed = [chat(" both ", True, True), chat("guide", True), chat("tools", tools=True)]
        args = ("--field", "messages:user", "--check-tools")
        within = "normalized_prompts_with_varying_prefix_or_tools"
        across = "overlap_with_varying_prefix_or_tools"
        combined = plain + changed + changed
        for left, right in [(combined, plain), (plain, combined), (combined, combined)]:
            result = self.compare(left, right, *args)
            other = result["compare"]
            self.assertEqual(result["chat_context"][within], 3 if left is combined else 0)
            self.assertEqual(other["chat_context"][within], 3 if right is combined else 0)
            self.assertEqual(other["overlap_with_varying_prefix"], 2)
            self.assertEqual(other["overlap_with_varying_tools"], 2)
            self.assertEqual(other[across], 3)
            self.assertEqual(other["overlap_exact_normalized"], 4)

        # All differences can also be between files, with no duplicates in either.
        result = self.compare(plain, changed, *args)
        self.assertEqual(result["chat_context"][within], 0)
        self.assertEqual(result["compare"]["chat_context"][within], 0)
        self.assertEqual(result["compare"][across], 3)

    def test_combined_context_requires_tools_and_two_chat_fields_for_overlap(self):
        chat = {"messages": [{"role": "user", "content": "Distance?"}]}
        flat = {"prompt": "Distance?"}
        old = self.compare([chat], [chat], "--field", "messages:user")
        self.assertNotIn("normalized_prompts_with_varying_prefix_or_tools", old["chat_context"])
        self.assertNotIn("overlap_with_varying_prefix_or_tools", old["compare"])
        mixed = self.compare([flat], [chat], "--compare-field", "messages:user", "--check-tools")
        self.assertNotIn("chat_context", mixed)
        self.assertNotIn("overlap_with_varying_prefix_or_tools", mixed["compare"])
        self.assertEqual(mixed["compare"]["overlap_with_varying_tools"], 0)

    def test_tools_group_once_per_prompt_with_resolved_matching_rows_only(self):
        bare = {"prompt": "Café", "keep": True}
        a = dict(bare, tools=[{"name": "a"}, {"name": "b"}])
        b = dict(bare, prompt=" Cafe\u0301 ", tools=list(reversed(a["tools"])))
        extra = [dict(bare, prompt="Other"), dict(a, prompt="Other")]
        left = [bare, dict(bare, tools=None), dict(bare, tools=[]),
                dict(a, keep=False), dict(a, prompt=" ")]
        for x, y in [(left, [a, b, b] + extra), ([a, b, b] + extra, left)]:
            report = self.compare(x, y, "--filter", "keep=True", "--check-tools")
            self.assertEqual(report["compare"]["overlap_with_varying_tools"], 1)
            counts = [part["normalized_prompts_with_varying_tools"]
                      for part in (report, report["compare"])]
            self.assertEqual(counts, [0, 2] if x is left else [2, 0])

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

    def test_scientific_number_variants_share_templates_only(self):
        left = ["Shift −4.2 mV", "Measure 3.5e−4 J", "Wait 10⁻⁷ s", "Scale 2×10⁺¹⁰ Hz"]
        right = ["Shift -3.1 mV", "Measure 2e+5 J", "Wait 10⁻⁸ s", "Scale 3×10⁹ Hz"]
        for a, b in zip(left, right):
            with self.subTest(a=a, b=b):
                result = self.compare([{"prompt": a}], [{"prompt": b}], "--compare-templates")
                self.assertEqual(result["compare"]["overlap_exact_normalized"], 0)
                self.assertEqual(result["compare"]["overlap_only_after_number_masking"], 1)

    def test_centered_dot_scientific_notation(self):
        for dot in ("·", "⋅", r"\cdot", r"\cdotp"):
            with self.subTest(dot=dot):
                number = f"1.2{dot}10⁻³"
                other = f"1.2 {dot} 10^{{-4}}"
                prompts = [f"Set {value} V" for value in (number, other, "5e-3")]
                summary, _ = inventory_stream(json.dumps({"prompt": p}) for p in prompts)
                self.assertEqual(summary["distinct_normalized_nfc"], 3)
                self.assertEqual(summary["distinct_number_masked"], 1)

                # A changing index should remain visible even as the measured value changes.
                labels = [f"T_{{1.2 {dot} 10^{{-{i}}}}}" for i in (3, 4)]
                indexed = [f"Measure {label} at {x} V" for label in labels for x in (number, "4e-3")]
                summary, _ = inventory_stream(json.dumps({"prompt": p}) for p in indexed)
                self.assertEqual(summary["distinct_number_masked"], 2)

    def test_centered_dot_preserves_other_products(self):
        for expression in ("3 · 4", r"3 \cdot 5^{2}", r"3 \cdots 10^{-4}", "3 N·m"):
            with self.subTest(expression=expression):
                prompts = (f"Use {expression}", "Use 3e-4")
                summary, _ = inventory_stream(json.dumps({"prompt": p}) for p in prompts)
                self.assertEqual(summary["distinct_number_masked"], 2)

    def test_number_mask_preserves_units_and_chemical_formulae(self):
        left = [{"prompt": "Use 5 cm²"}, {"prompt": "Measure H₂O"}, {"prompt": "Rate 2 s⁻¹"}]
        right = [{"prompt": "Use 8 cm³"}, {"prompt": "Measure H₂O₂"}, {"prompt": "Rate 3 s⁻²"}]
        result = self.compare(left, right, "--compare-templates")
        self.assertEqual(result["compare"]["overlap_number_masked"], 0)

    def test_numeric_subscripts_identify_distinct_quantities(self):
        for first, second in [
            ("T_{1}", "T_{2}"),
            (r"\mathrm{T}_{1}", r"\mathrm{T}_{2}"),
            ("E_{1/2}", "E_{3/2}"),
            (r"E_{\frac{1}{2}}", r"E_{\frac{3}{2}}"),
            ("m_{- 1}", "m_{+ 1}"),
            ("T_1", "T_2"),
            ("T_{10^{-3}}", "T_{10^{-4}}"),
            ("T_{10^(− 3)}", "T_{10^(− 4)}"),
            ("T_{10⁻³}", "T_{10⁻⁴}"),
            ("T_{1e-3}", "T_{1e-4}"),
            (r"T_{1.2 \times 10^{-3}}", r"T_{1.3 \times 10^{-3}}"),
            ("T_{-2×10⁻³}", "T_{-2×10⁻⁴}"),
            ("T_{2^{3}}", "T_{3^{3}}"),
        ]:
            with self.subTest(first=first, second=second):
                prompts = [f"Fit {first} at 2 mT", f"Fit {first} at 3 mT", f"Fit {second} at 2 mT"]
                summary, _ = inventory_stream(json.dumps({"prompt": p}) for p in prompts)
                self.assertEqual(summary["distinct_normalized_nfc"], 3)
                self.assertEqual(summary["distinct_number_masked"], 2)

    def test_subscript_preserves_only_the_index(self):
        out = self.compare(
            [{"prompt": r"Measure T_{1} from {24} shots at 2e-4 T"}],
            [{"prompt": r"Measure T_{1} from {48} shots at 7e-3 T"}],
            "--compare-templates",
        )
        self.assertEqual(out["compare"]["overlap_only_after_number_masking"], 1)

    def test_mixed_exponent_notation(self):
        left = ["Wait 3.2e-5 s", "Read 1.3×10⁻⁵ V", "Power 10⁻⁴ W", "Area 8e-4 cm^2"]
        right = ["Wait 6 × 10⁻⁹ s", r"Read 2 \times 10^{-3} V", "Power 10^-3 W", "Area .7×10^3 cm^2"]
        for a, b in zip(left, right):
            with self.subTest(a=a, b=b):
                result = self.compare([{"prompt": a}], [{"prompt": b}], "--compare-templates")
                self.assertEqual(result["compare"]["overlap_exact_normalized"], 0)
                self.assertEqual(result["compare"]["overlap_only_after_number_masking"], 1)

    def test_ascii_multiplier_requires_a_power_of_ten(self):
        for value in ["1.2 x 10^{-6}", "3X10⁻²", "4 x 10 ^ −8"]:
            with self.subTest(value=value):
                result = self.compare(
                    [{"prompt": f"Measure {value} m^2"}],
                    [{"prompt": "Measure 5e-5 m^2"}], "--compare-templates",
                )
                self.assertEqual(result["compare"]["overlap_exact_normalized"], 0)
                self.assertEqual(result["compare"]["overlap_only_after_number_masking"], 1)
        for expression in ["2 x 10", "2 x 12^3", "2 x 10^z", "x 10^-4", "1 x 10^0.5"]:
            with self.subTest(expression=expression):
                result = self.compare(
                    [{"prompt": f"Measure {expression} m^2"}],
                    [{"prompt": "Measure 5e-5 m^2"}], "--compare-templates",
                )
                self.assertEqual(result["compare"]["overlap_number_masked"], 0)

    def test_space_before_scientific_caret(self):
        for value in ["2 × 10 ^ 5", r"2 \times 10 ^ {-5}", "10 ^ −2"]:
            with self.subTest(value=value):
                result = self.compare(
                    [{"prompt": f"Area {value} cm ^ 2"}],
                    [{"prompt": "Area 2e5 cm ^ 2"}],
                    "--compare-templates",
                )
                self.assertEqual(result["compare"]["overlap_exact_normalized"], 0)
                self.assertEqual(result["compare"]["overlap_only_after_number_masking"], 1)

    def test_unit_powers_and_ordinary_products_are_not_measurement_values(self):
        pairs = [
            ("Use 5 cm^2", "Use 4 cm^3"),
            ("Use 5 cm ^ 2", "Use 4 cm ^ 3"),
            ("Rate 2 s^{-1}", "Rate 2 s^{-2}"),
            ("Scale 3 × 10", "Scale 3e1"),
            ("Use 4 × 12^3", "Use 4e3"),
        ]
        for a, b in pairs:
            with self.subTest(a=a, b=b):
                result = self.compare([{"prompt": a}], [{"prompt": b}], "--compare-templates")
                self.assertEqual(result["compare"]["overlap_number_masked"], 0)

    def test_tex_fractional_exponents_preserve_units(self):
        for power in (r"m^{\frac{1}{2}}", r"s^{-\tfrac{1}{2}}", r"m^{\dfrac{-1}{2}}"):
            with self.subTest(power=power):
                left = [{"prompt": "Use 3 " + power}]
                right = [{"prompt": "Use 7 " + power.replace("{2}", "{3}")}]
                result = self.compare(left, right, "--compare-templates")
                self.assertEqual(result["compare"]["overlap_number_masked"], 0)
                right = [{"prompt": "Use 7 " + power}]
                result = self.compare(left, right, "--compare-templates")
                self.assertEqual(result["compare"]["overlap_only_after_number_masking"], 1)

    def test_signed_tex_exponents_keep_their_dimensions(self):
        for power in (r"m^{\frac{- 1}{2}}", r"s^{\tfrac{+ 1}{2}}", r"m^{\dfrac{1}{− 2}}"):
            with self.subTest(power=power):
                prompts = ["Use 3 " + power, "Use 7 " + power, "Use 3 " + power.replace("1", "3"),
                           "Use 3 " + power.replace("2", "5")]
                counts, _ = inventory_stream(json.dumps({"prompt": p}) for p in prompts)
                self.assertEqual(counts["distinct_number_masked"], 3)
        # The same fractions outside an exponent still represent variable values.
        prompts = [r"Mass \frac{- 1}{2} kg", r"Mass \frac{- 3}{5} kg"]
        counts, _ = inventory_stream(json.dumps({"prompt": p}) for p in prompts)
        self.assertEqual(counts["distinct_number_masked"], 1)

    def test_parenthesized_power_of_ten_masks_only_integer_exponents(self):
        left = [{"prompt": p} for p in ("Mass 2 × 10^(−5) g", "Field 10^( 3 ) T",
                                         "Unit 2 m^(2)", "Power 10^(1/2)")]
        right = [{"prompt": p} for p in ("Mass 3e-7 g", "Field 500 T",
                                          "Unit 2 m^(3)", "Power 10^(1/3)")]
        result = self.compare(left, right, "--compare-templates")
        self.assertEqual(result["compare"]["overlap_only_after_number_masking"], 2)

    def test_spaces_after_signs_in_exponents(self):
        left = [{"prompt": p} for p in ("Mass 2 × 10^(− 5) g", "Field 10^{+ 3} T",
                                         "Time 4 x 10^- 2 s", "Unit 2 m^(− 2)",
                                         "Power 10^(- 1/2)", "Root 10^− 1/2")]
        right = [{"prompt": p} for p in ("Mass 2e-5 g", "Field 1000 T", "Time 0.04 s",
                                          "Unit 4 m^(− 3)", "Power 10^(- 1/3)", "Root 10^− 1/3")]
        for a, b, expected in ((left[:3], right[:3], 3), (left[3:], right[3:], 0)):
            with self.subTest(expected=expected):
                result = self.compare(a, b, "--compare-templates")
                self.assertEqual(result["compare"]["overlap_exact_normalized"], 0)
                self.assertEqual(result["compare"]["overlap_only_after_number_masking"], expected)

    def test_fractional_unit_powers_are_not_measurement_values(self):
        left = [{"prompt": q} for q in (
            "Toughness 3 MPa m^{1/2}", "Rate 8 s^{-1/2}",
            "Size 8 m^{0.5}", "Time 1 s^0.2", "Factor 10^1.5",
        )]
        right = [{"prompt": q} for q in (
            "Toughness 7 MPa m^{3/2}", "Rate 7 s^{-1/3}",
            "Size 9 m^{1.5}", "Time 7 s^0.3", "Factor 10^1.6",
        )]
        result = self.compare(left, right, "--compare-templates")
        self.assertEqual(result["compare"]["overlap_number_masked"], 0)
        same_power = [{"prompt": "Toughness 4.3e-4 MPa m^{1/2}"}]
        result = self.compare(left, same_power, "--compare-templates")
        self.assertEqual(result["compare"]["overlap_only_after_number_masking"], 1)

    def test_unbraced_and_parenthesized_unit_powers(self):
        for form in ("m^1/{}", "m^−1/{}", "m^(1 / {})"):
            with self.subTest(form=form):
                left = [{"prompt": "Use 3 " + form.format(2)}]
                right = [{"prompt": "Use 7 " + form.format(3)}]
                result = self.compare(left, right, "--compare-templates")
                self.assertEqual(result["compare"]["overlap_number_masked"], 0)

    def test_compact_fraction_is_not_an_integer_power_of_ten(self):
        for form in ("10^1/{}", "2 × 10^−1/{}", "10 ^ +12/{}"):
            with self.subTest(form=form):
                result = self.compare(
                    [{"prompt": "Scale " + form.format(2)}],
                    [{"prompt": "Scale " + form.format(3)}],
                    "--compare-templates",
                )
                self.assertEqual(result["compare"]["overlap_number_masked"], 0)

    def test_division_after_integer_power_of_ten(self):
        for form in ("10^{} / {}", "10^{{{}}}/{}", "10^{}/{}.5"):
            with self.subTest(form=form):
                result = self.compare(
                    [{"prompt": "Scale " + form.format(2, 3)}],
                    [{"prompt": "Scale " + form.format(4, 5)}],
                    "--compare-templates",
                )
                self.assertEqual(result["compare"]["overlap_only_after_number_masking"], 1)

    def test_separate_divisor_remains_a_measured_value(self):
        result = self.compare(
            [{"prompt": "Divide 2 m^2 / 3"}], [{"prompt": "Divide 6 m^2 / 7"}],
            "--compare-templates",
        )
        self.assertEqual(result["compare"]["overlap_only_after_number_masking"], 1)

    def test_comparison_options_require_a_second_file(self):
        for flags in [
            ["--compare-field", "messages:user"],
            ["--compare-filter", "subject=Physics"],
            ["--compare-unfiltered"],
            ["--compare-templates"],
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
