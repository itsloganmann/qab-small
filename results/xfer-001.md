# Transfer study XFER-001 · Gemma 4 31B IT

16–17 December 2026 · Pranav Reddy · [Protocol](xfer-001/PROTOCOL.md) · [Scores](xfer-001/report.json) · [Job log](xfer-001/xfer.log) · [Code](xfer-001/xfer/)

**Answer-only training on the seven pulse designs improved Gemma on the eleven readout designs by 8 to 11 points over a matched control in all three seeds.** It passed the pre-registered transfer rule, against our own prediction. Training on 15 designs and testing on three unseen readout designs gave larger gains, but they did not hold on the shortcut-resistant questions. Every trained model stayed below the calibration rule.

![XFER-001 results card](xfer-001/card.png)

## Pipeline at a glance

```mermaid
flowchart TB
    subgraph DATA["1 · Data"]
        direction LR
        T["train.jsonl at 3bc74c5<br/>1,152 decisions · 18 designs"]
        N["Nemotron quantum MCQ<br/>1,152 rows, answer-only"]
    end
    subgraph SPLIT["2 · Splits (frozen)"]
        direction LR
        X["Split X<br/>train 7 pulse designs<br/>test 11 readout designs"]
        D["Split D<br/>train 15 designs<br/>test 3 unseen readout designs"]
    end
    subgraph TRAIN["3 · Arms · Gemma 4 31B IT, 4-bit"]
        direction LR
        U["Untuned"]
        Q["QAB QLoRA<br/>split train rows"]
        C["Control QLoRA<br/>Nemotron rows"]
    end
    subgraph SCORE["4 · Score"]
        direction LR
        E["Best choice A–E<br/>highest next-token logit"]
        R["report.py<br/>QAB − control per seed<br/>group bootstrap 95% CI"]
        P{"Pass rule<br/>3 seeds · ≥5 pts<br/>CI > 0 on all and<br/>shortcut-resistant rows"}
    end
    T --> X & D
    X & D --> Q
    N --> C
    U & Q & C --> E --> R --> P
    P -->|X| PASS["Transfer shown"]
    P -->|D| FAIL["Not shown"]
```

Each trained arm runs once per seed (1, 2, 3) on each split, so a full run is 2 untuned evaluations and 12 fits. The no-model rules (hold, options only, rehearsal, calibration) are scored on the same test rows for comparison.

```mermaid
flowchart TB
    subgraph X["Split X · cross-family"]
        direction LR
        XP["Pulse designs<br/>04 05 07 10 11 12 13<br/>448 train rows"] -.->|"no overlap"| XR["Readout designs<br/>01 02 04 05 06 08 10 11 12 14 15<br/>704 test rows · 387 resistant"]
    end
    subgraph D["Split D · unseen designs"]
        direction LR
        DT["7 pulse + 8 readout designs<br/>960 train rows"] -.->|"no overlap"| DH["readout-12 · 14 · 15<br/>192 test rows · 103 resistant"]
    end
```

A shortcut-resistant row is one where the options-only rule, which ignores the measurements, picks the wrong action. A model can only score there by using the measurements.

```mermaid
sequenceDiagram
    participant P as Protocol
    participant A as Run a (spot)
    participant B as Run b (on demand)
    participant Dd as Run d (on demand)
    participant S as report.py
    P->>A: frozen 16 Dec 20:14 UTC
    A--xA: preempted during model download, no predictions
    P->>B: splits D then X, 4h20m cap
    B->>S: 13 of 14 prediction sets
    Note over B: cap reached before X control seed 3
    P->>Dd: X control seed 3 only
    Dd->>S: control seed 3, plus untuned X (identical to run b)
    S->>S: X passes · D does not
```

## Question and design

Does training on QAB Small decisions help on QAB Small decisions the model did not train on, beyond what the same amount of generic quantum training does? The protocol was frozen before the first run.

| Split | Train | Test | What it measures |
| --- | --- | --- | --- |
| X | 448 pulse rows (7 designs) | 704 readout rows (11 designs) | Transfer to the other family |
| D | 960 rows (15 designs) | 192 rows of readout-12, 14 and 15 | Unseen designs in a trained family |

All rows come from [train.jsonl](../train.jsonl) at 3bc74c5. The evaluation set was not used. No group appears in both training and test. Shortcut-resistant rows are test rows where the options-only rule, which ignores the measurements, picks the wrong action: 387 of 704 in X and 103 of 192 in D.

Three arms share one checkpoint, google/gemma-4-31B-it at 842da37, loaded in 4-bit:

1. Untuned.
2. QAB: answer-only QLoRA on the split's training rows.
3. Control: the same QLoRA recipe and budget on 1,152 quantum mechanics multiple-choice questions from [Nemotron-SFT-Science-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Science-v2) (CC BY-SA 4.0), converted to the same answer-only format.

Each trained arm ran 72 updates of 16 examples with seeds 1, 2 and 3. The prediction is the highest next-token logit among A to E. Full settings are in the [protocol](xfer-001/PROTOCOL.md).

**Pass rule, per split.** All three seeds must finish for both trained arms. In every seed, QAB must beat the control by at least 5 points on all test rows, and the 95% group-bootstrap interval of that gain must exclude zero on all rows and on the shortcut-resistant rows.

## Results

Correct choices out of the test rows. Seeds are listed as 1 / 2 / 3.

| Split | Rows | Untuned | Control | QAB | Options only | Rehearsal rule | Calibration rule |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| X | all 704 | 201 | 199 / 217 / 203 | 274 / 276 / 277 | 317 | 301 | 494 |
| X | resistant 387 | 96 | 96 / 100 / 95 | 122 / 131 / 124 | 0 | 146 | 263 |
| D | all 192 | 57 | 62 / 59 / 60 | 101 / 108 / 98 | 89 | 76 | 124 |
| D | resistant 103 | 24 | 30 / 27 / 27 | 36 / 40 / 35 | 0 | 36 | 65 |

QAB minus control in percentage points, with 95% group-bootstrap intervals (10,000 draws, resampling groups):

| Split | Seed | All rows | Shortcut-resistant rows | Seed meets rule |
| --- | ---: | --- | --- | --- |
| X | 1 | +10.7 [6.8, 14.5] | +6.7 [1.7, 11.9] | yes |
| X | 2 | +8.4 [4.8, 12.1] | +8.0 [3.6, 12.4] | yes |
| X | 3 | +10.5 [7.4, 13.6] | +7.5 [4.0, 11.2] | yes |
| D | 1 | +20.3 [12.5, 29.2] | +5.8 [−7.6, 19.0] | no |
| D | 2 | +25.5 [18.8, 32.8] | +12.6 [1.9, 23.4] | yes |
| D | 3 | +19.8 [13.0, 26.6] | +7.8 [−3.6, 19.2] | no |

**X: transfer shown. D: transfer not shown.** These numbers come from [report.py](xfer-001/xfer/report.py) on the [job log](xfer-001/xfer.log). The no-model columns come from the [split manifest](xfer-001/manifest.json).

## Against the predictions written before the run

- **D.** We predicted a 5 to 15 point gain over control, still below the calibration rule. The gain was 20 to 26 points, and it stayed below the rule. On resistant rows it shrank by more than half, as predicted, and its interval included zero in two seeds.
- **X.** We predicted no meaningful transfer, within 3 points of control. The gain was 8 to 11 points on all rows and 7 to 8 points on resistant rows, in every seed. This prediction was wrong.
- **Control.** Generic quantum training barely moved the model: 199 to 217 against 201 untuned on X, and 59 to 62 against 57 on D. The QAB gain is therefore not explained by fine-tuning or answer format alone.

## Limits

- **Still below simple rules.** Every trained model scored below the calibration rule on every row set. On X it also scored below options only and the rehearsal rule, including on resistant rows (122 to 131 against 146). The model learned something the control did not, but it is not yet a better decision maker than a hand-written heuristic.
- **Narrow setup.** One base model, answer-only targets, 72 updates per fit, and best-choice accuracy only. Answer-only fine-tuning is the format that usually transfers worst, and reasoning traces or reinforcement learning were not tested.
- **Unverified control labels.** The control's answers come from model-written solutions and were not checked.
- **Small D test set.** Its 103 resistant rows from three designs give wide intervals.
- **Not yet broken down.** We have not checked whether the X gain is spread across the eleven readout designs or whether it reflects a preference for particular actions. Both checks can be run on the existing log.

## Runs and receipts

The runs used one NVIDIA L40S each on Nebius serverless jobs.

| Run | What it ran | Outcome |
| --- | --- | --- |
| a | everything, spot capacity | Preempted while downloading the model. No predictions. |
| b | D then X, on demand, 4h20m cap | 13 of 14 prediction sets. The cap ended it before X control seed 3. |
| d | X control seed 3, and untuned X again | Completed. Untuned X matched run b on all 704 predictions. |

[xfer.log](xfer-001/xfer.log) holds the XFER lines of runs b and d. The serverless log cuts lines at 16 KiB, so the two untuned lines that list test ids were rejoined from consecutive log lines. The rejoined ids match each split's test order exactly. The current [job.py](xfer-001/xfer/job.py) (SHA-256 `08ef08ac…`) logs a hash of the test order instead of the ids, and it can rerun a single arm. Run b used the earlier version (`9bfb7eb0…`), which differs only in those two changes.

Each QAB fit took 1,280 to 1,380 seconds and each control fit about 720 seconds.

To reproduce the scores:

```sh
cd results/xfer-001
python xfer/report.py xfer.log ../../train.jsonl
```
