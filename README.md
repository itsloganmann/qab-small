<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/emula-on-dark.svg">
  <img src="brand/emula-on-light.svg" width="162" alt="Emula Labs">
</picture>

# QAB Small

Can a model use calibration measurements to choose a better pulse or readout setting? Each task offers five actions, including keeping the current setting.

[**Browse the 18 designs**](tasks/README.md) · [Training data](train.jsonl) · [Evaluation prompts](eval.jsonl) · [Methods and costs](results/03B.md) · [Quantum Agent Bench](https://github.com/itsloganmann/quantum-agent-bench-public)

## Training and evaluation

Both splits sample new conditions from the same **18 designs**. The evaluation measures performance on familiar designs. Testing a new workflow requires a separate evaluation.

| Split | Pulse | Readout | Groups | Decisions | Answers |
| --- | ---: | ---: | ---: | ---: | --- |
| Training | 448 | 704 | 144 | 1,152 | A to E |
| Evaluation | 224 | 352 | 72 | 576 | Withheld |

Each group contains eight related decisions. Each design contributes eight training groups and four evaluation groups. These cases are separate from the original benchmark leaderboard.

## Use the data

Each JSON line contains an `id`, a design in `task`, a simulation `group` and a `prompt`. Give the model only the prompt. Return a single capital letter. A keeps the setting. B through E select options a through d. Only training rows include an `answer`.

The training label maximizes simulated success on separately sampled operations. Calibration estimates break ties. The evaluation key and per-option outcomes stay private. Reserve fresh cases before a new study because the prompts are public.

Run `uv run --no-project python verify.py` to check file digests, schemas and split separation. To rebuild the figure, run `uv run --no-project --with matplotlib==3.11.2 python results/plot_outcomes.py`.

The proposed NVIDIA quantum mechanics comparison has no result. Each dataset comparison requires a separate adapter and timing record.

## Gemma chose better settings. How much did that help?

In [Study 03B](results/03B.md), Gemma 4 31B IT selected the best action **396 times in 576 decisions** after training, up from 223. A simple calibration rule still did better, with 439.

Several choices can produce nearly identical outcomes. Simulated operation success rose from **70.38% to 72.20%**, below the two-point improvement target. The study used one training seed. Neither outside test established transfer.

![Best-choice accuracy rose 30.03 points and operation success rose 1.82 points. Both outside test intervals include zero.](results/03B-outcomes.png)

[Counts and intervals](results/03B.json) · [Chart source](results/plot_outcomes.py) · [Original scorecard](results/03B.png)

## Can a shortcut pick the answer?

A rule that ignores all measurements picked 552 of 1,152 training labels. Changing the order of the options never changed which action it picked. [See the training audit and run the checks](results/measurement-audit.md).

## Source

Logan Mann and Pranav Reddy, Quantum Agent Bench. Adapted from the [operating-window generators, version 2](https://github.com/itsloganmann/quantum-agent-bench-public/tree/dde3485cbabceb2d670d76d98b81675035b0317d/integrations/harbor/followup/operating_windows) with new simulated conditions and one decision per prompt. The files here contain only QAB Small examples. Follow the source links in the methods for the external datasets and their terms.
