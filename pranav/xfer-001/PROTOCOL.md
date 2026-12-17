# QAB-XFER-001 v0.1 | Frozen protocol

**Approval.** Pranav approved "QAB-XFER-001 v0.1, the two-day transfer test under $10 in
credits" on a decision card in the Claude project thread "Resume QAB Small transfer work",
2026-12-16 20:04 UTC. Scope: reuse the published QAB Small training rows, no new task
generator, promotional Nebius credits only, no paid overage. Balance at approval: $9.73.

**Frozen at** the commit that adds this file. Nothing below changes after the first cloud run.
A later change gets a new version and a new approval.

## Question

Does answer-only training on QAB Small decisions improve a model on quantum decisions it did
not train on, beyond a format-matched quantum control with the same training budget?

## Data

- QAB Small `train.jsonl` at itsloganmann/qab-small 3bc74c5, SHA-256
  `05a20d3ca19c34587cc8dc969d431822061fb5ed0fc57599e9e4d871ef804f5d`. 1,152 labeled decisions
  from 7 pulse and 11 readout designs. `eval.jsonl` is not used. Its labels are withheld.
- Control: the first 1,152 convertible quantum mechanics rows of Nemotron-SFT-Science-v2
  `syn_mcq.jsonl` at 4fc66ae (CC BY-SA 4.0), converted to answer-only by `xfer/control.py`.

## Splits

| Split | Train | Test | What it measures |
| --- | --- | --- | --- |
| X | 448 pulse rows (7 designs) | 704 readout rows (11 designs) | Cross-family transfer |
| D | 960 rows (15 designs) | 192 rows of readout-12, 14, 15 | Unseen designs, same family |

No group appears in both train and test. The held-out designs were fixed by sorted order
before any model result.

**Shortcut-resistant subset.** Test rows where the options-only rule is wrong: 387 of 704 (X)
and 103 of 192 (D). The options-only rule scores 0 there by construction.

## No-model rules on the test sets

| Rule | X all (704) | X resistant (387) | D all (192) | D resistant (103) |
| --- | ---: | ---: | ---: | ---: |
| Always hold | 88 | 19 | 24 | 6 |
| Options only | 317 | 0 | 89 | 0 |
| Best rehearsal | 301 | 146 | 76 | 36 |
| Calibration rule | 494 | 263 | 124 | 65 |

## Arms

Same checkpoint for all arms: google/gemma-4-31B-it at 842da37, 4-bit NF4, bfloat16 compute,
non-thinking chat template. Prediction is the highest next-token logit among A to E.

1. Untuned base.
2. QAB: answer-only QLoRA on the split's training rows.
3. Control: answer-only QLoRA on the Nemotron quantum rows.

Each trained arm: LoRA rank 32, alpha 64, dropout 0.05 on language-model attention and MLP
projections. 72 updates of 16 examples (micro-batch 4, accumulation 4). AdamW, peak learning
rate 5e-5, 5 warm-up steps, cosine to 10%, weight decay 0.01, clipping 1. Supervised tokens:
the answer letter and the end-of-turn marker. Seeds 1, 2 and 3 for each trained arm and split.
The QAB arm repeats its smaller training set to reach 72 updates.

## Predictions (written before any run)

- Split D: QAB beats control by 5 to 15 points on all rows, and stays below the calibration rule.
- Split X: no meaningful transfer. QAB is within 3 points of control.
- On the shortcut-resistant subset the QAB gain shrinks by at least half.

## Pass rule (transfer is claimed only if all hold, per split)

1. Three seeds completed for both trained arms.
2. In every seed, QAB minus control is at least 5 points on all test rows.
3. In every seed, the 95% group-bootstrap interval of that gain excludes zero on all rows and
   on the shortcut-resistant subset.

Anything else is reported as no demonstrated transfer. Results are always shown beside the
four no-model rules and the untuned base. A model below the calibration rule is reported as
such, whatever the gain over control.

## Limits

- Answer-only targets. Published studies find answer-only SFT transfers worst. This run tests
  the format that Study 03B used. It does not test reasoning traces or RL.
- Best-choice accuracy only. The training file has no outcomes for the alternatives, so
  simulated success cannot be recomputed here.
- One base model. The control's labels come from model-written solutions and are not verified.

## Run and receipts

- `xfer/job.py` runs every arm on one GPU and prints `XFER {json}` lines. The exported job
  log is the receipt. `xfer/report.py LOG` applies the pass rule.
- Platform: Nebius serverless job, L40S (`submit.sh`), on demand after a spot attempt was
  preempted. Stop before any charge beyond promotional credit. If preempted, rerun only the missing split and seed.
- Tests: `uv run --no-project --with pytest python -m pytest -q tests`.
