# QAB Small

Which adjustment should a quantum device make after calibration? Each prompt shows a single simulated operating window and five actions. Choose a pulse correction or a readout rule, including the option to keep the current setting.

[Training set](train.jsonl) · [Evaluation set](eval.jsonl) · [Accuracy and cost](results/03B.png) · [Original Quantum Agent Bench](https://github.com/itsloganmann/quantum-agent-bench-public)

| Split | Pulse decisions | Readout decisions | Simulation groups | Total | Included answers |
| --- | ---: | ---: | ---: | ---: | --- |
| Training | 448 | 704 | 144 | 1,152 | A to E |
| Evaluation | 224 | 352 | 72 | 576 | Withheld |

The two splits use independent simulation draws from the same **18 designs**. Each design contributes eight training groups and four evaluation groups. A group contains eight related decisions. This tests new conditions within familiar designs. The [original 52-task benchmark](https://github.com/itsloganmann/quantum-agent-bench-public#tasks) has its own cases, grades and leaderboard. No leaderboard case is in these files.

## Use the files

Each UTF-8 JSON line contains an `id`, a design name in `task`, a simulation `group` and a `prompt`. Only the training file has an `answer`. Provide just the prompt to the model. Return one capital letter. A keeps the existing setting and B through E select options a through d. The training label maximizes simulated success on separately sampled operations, with calibration estimates breaking ties.

Run `python3 verify.py` to verify the file digests, schemas and split separation. It uses the Python standard library. The evaluation answer key and per-option simulation outcomes stay private, so the public files support prediction and integrity checks only. For an independent future test, reserve fresh draws before training. Public prompts can enter later training corpora.

## What changed after training?

Gemma 4 31B IT chose the best option on **396 of 576** evaluation decisions after QAB Small training, up from **223** before training. A simple calibration rule got **439**. On the two outside tests, the model answered five more CompMath-MCQ questions and three more numeric DROP questions correctly. Neither gain met the study target. Both confidence intervals include zero.

![Untuned and QAB Small evaluation accuracy, training size, time and cost](results/03B.png)

[Read the methods and limitations](results/03B.md) · [Download evaluation counts and costs](results/03B.json)

Each public training comparison requires one named dataset, its own adapter and a separate timing receipt. The proposed NVIDIA quantum mechanics comparison has no results yet.

## Source

Logan Mann and Pranav Reddy, Quantum Agent Bench. Adapted from the [operating-window generators, version 2](https://github.com/itsloganmann/quantum-agent-bench-public/tree/dde3485cbabceb2d670d76d98b81675035b0317d/integrations/harbor/followup/operating_windows) with new simulated conditions and one decision per prompt. The files here contain only QAB Small examples. Follow the source links in the methods for the external datasets and their terms.
