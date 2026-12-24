<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/emula-on-dark.svg">
  <img src="brand/emula-on-light.svg" width="162" alt="Emula Labs">
</picture>

# QAB Small

Can a model use calibration measurements to choose a better pulse or readout setting? Each task offers five actions, including keeping the current setting.

[tasks/](tasks/) contains 18 Harbor training packages. Each has 64 decisions from [train.jsonl](train.jsonl), for 1,152 in total. The 576 [evaluation prompts](eval.jsonl) use separate simulations of the same designs. Their answers are withheld.

```sh
harbor run -p tasks/control-pulses-04 -a oracle
```

The [post-training study](results/03B.md) reports held-out results and costs. The [measurement audit](results/measurement-audit.md) examines what can be inferred from the training inputs alone.
The [transfer study](results/xfer-001.md) tests whether training on some designs helps on designs the model did not train on.

## Screen external control datasets for repeated prompts

Multi-trace SFT datasets often save multiple solutions for the same question, so row counts can overstate unique problem counts. Use [tools/dedupe_inventory.py](tools/dedupe_inventory.py) (standard library only) to count distinct exact, whitespace-normalized NFC, and number-masked prompts, report duplicate frequency histograms, compute shortfalls against target sizes, and check cross-file overlap:

```sh
python3 tools/dedupe_inventory.py train.jsonl --targets 432,1728,6912
python3 tools/dedupe_inventory.py vendor.jsonl.gz --field messages:user --compare rqa.jsonl.gz
python3 tools/dedupe_inventory.py train.jsonl --compare public.jsonl.gz --compare-field messages:user --compare-filter meta.subject=Physics
python3 -m unittest discover -s tests -v
```

The tool stops on duplicate keys within a JSON object and reports the file and line. A repeated key could silently replace a prompt or change which rows match a filter.

The second file inherits the first file’s field and filters. Use `--compare-field` to read a different schema, `--compare-filter` to replace the inherited filters, or `--compare-unfiltered` to clear them. Check `compare.overlap_coverage` before interpreting zero matches. Only readable prompts in matching rows enter the comparison. Different wording can hide the same problem even when every row resolves.

Use `--check-typography` to flag copies that look alike in a viewer. For example, a zero-width space between `m` and `V` hides a match with `mV`. This check removes zero-width spaces, word joiners, byte order marks and soft hyphens, and maps the Unicode minus sign to ASCII minus. It preserves case, exponents and subscripts. Review flagged groups before combining data. The ordinary counts stay unchanged.

`typography_variant_groups` counts groups with multiple normalized spellings within a file. With `--compare`, `compare.overlap_only_after_typography` counts shared groups where the files have no normalized spelling in common. Both counts exclude rows that become empty, reported as `empty_after_typography`.

Add `--compare-templates` to `--compare` to catch prompts such as “Scale 5” and “Scale 10”. `compare.overlap_number_masked` counts distinct templates shared after masking numbers. `compare.overlap_only_after_number_masking` counts the subset with no exact normalized prompt in common. Each template counts once, even if many values repeat. The mask treats 2e−5, 2 × 10⁻⁵, `2 x 10^-5`, `2 \times 10^{-5}`, `2 \cdot 10^{-5}` and 2·10⁻⁵ as single numbers. It preserves unit exponents in both cm² and `cm^2` so that area and volume stay distinct. It also keeps numeric subscripts such as `T_{1}` and `T_{2}` distinct. Review matches before excluding examples. Different problems can share a template, and paraphrases can still slip through.

When some prompts start with the same answer instructions, save those instructions alone in a UTF-8 file and add `--check-preamble guide.txt`. Repeat the flag for each distinct introduction, for example `--check-preamble short.txt --check-preamble detailed.txt`. A question counts once even if both introductions occur. Each file's `preamble_pairs` counts distinct questions seen both with and without that opening text. With `--compare`, `compare.overlap_across_preamble` counts the same pairs across files in either direction, once per question. A question can also have an exact match. Separate the instructions from the question with at least one whitespace character, such as a space, tab or line break. It leaves the original counts unchanged. Check whether the instructions change the task before grouping any matches.

For final instructions, use `--check-ending ending.txt`. Supply one UTF-8 file per ending. For example, if the file contains `Round to metres.`, the tool can pair `Length? Round to metres.` with `Length?`. If you also pass `--check-preamble`, the same check can remove one supplied introduction along with the ending. Whitespace must separate each instruction from the question. `ending_pairs` counts distinct matching questions in each file. `compare.overlap_across_ending` counts them across files in either direction. These counts can overlap with the preamble counts. Review the questions before excluding any rows.

If both copies have instructions, add `--check-wrapped` to the preamble or ending checks. For example, `Explain. Length?` and `Length? Round.` share a question when you supply `Explain.` and `Round.` as guides. The question can be absent on its own. Each file’s `wrapped_pairs` counts distinct bodies found inside different normalized prompts. With `--compare`, `compare.overlap_across_wrappers` counts these bodies across files. Identical prompts alone do not count. The tool tries removing one opening, one ending, or both. The same two prompts can share several bodies if the guides overlap. Review matches before combining records.

For `messages:user`, `chat_context` counts readable rows with earlier messages and normalized questions with different preceding messages. When both files use this field, `compare.overlap_with_varying_prefix` counts shared questions whose preceding messages vary within or across files. Check these before treating repeated questions as equivalent. For example, “Find the distance” can ask for metres in one conversation and kilometres in another. Prompt counts and overlap still use the first user text alone.

Use `--check-tools` when copies of the same question could offer different tools. For example, one copy might declare a calculator. Each file’s `normalized_prompts_with_varying_tools` counts distinct questions with different top-level `tools` values. With `--compare`, `compare.overlap_with_varying_tools` counts shared questions with any such difference within or across files. Missing, null and empty lists are equivalent. Object key order is ignored, list order is preserved. Only resolved prompts that pass the filters count. A declaration alone cannot establish that a tool ran or was available.

With `--field messages:user --check-tools`, each file also reports `first_turn_tool_messages`. Its `rows` count includes each matching, readable chat with a `tool` message between the first user message and the next user message or end of the chat. If `tools` is missing, null or an empty list, the row also counts toward `rows_without_declarations` and its normalized question counts once toward `prompts_without_declarations`. An assistant request alone does not count. These counts describe the recorded roles. They cannot verify execution or change prompt identity.

For chat data with `--check-tools`, use `chat_context.normalized_prompts_with_varying_prefix_or_tools` to count questions that need either check. One question can change both its instructions and its tools. Adding the two separate counts would count it twice. When both files use `messages:user`, `compare.overlap_with_varying_prefix_or_tools` counts each affected shared question once.

## Who did what

Each piece of work has one lead author. Git history has the details.

| Work | Files | Lead |
| --- | --- | --- |
| Dataset release, verifier and design map | [train.jsonl](train.jsonl), [eval.jsonl](eval.jsonl), [verify.py](verify.py) | Logan Mann |
| Harbor training packages | [tasks/](tasks/) | Logan Mann |
| Post-training study 03B | [03B.md](results/03B.md), [03B.json](results/03B.json), [03B.png](results/03B.png) | Logan Mann |
| Outcome comparison for 03B | [03B-outcomes.png](results/03B-outcomes.png), [plot_outcomes.py](results/plot_outcomes.py) | Pranav Reddy |
| Measurement and shortcut audit | [measurement-audit.md](results/measurement-audit.md), [check_shortcuts.py](results/check_shortcuts.py), [design_counts.py](results/design_counts.py) | Pranav Reddy |
| Decision audit | [decision-audit.md](results/decision-audit.md), [decision_audit.py](results/decision_audit.py) | Pranav Reddy |
| Transfer study XFER-001 | [xfer-001.md](results/xfer-001.md), [xfer-001/](results/xfer-001/) | Pranav Reddy |

## Source

Logan Mann and Pranav Reddy, Quantum Agent Bench. Adapted from the [operating-window generators, version 2](https://github.com/itsloganmann/quantum-agent-bench-public/tree/dde3485cbabceb2d670d76d98b81675035b0317d/integrations/harbor/followup/operating_windows) with new simulated conditions and one decision per prompt. The files here contain only QAB Small examples. Follow the source links in the methods for the external datasets and their terms.
