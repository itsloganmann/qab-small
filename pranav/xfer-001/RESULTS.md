# QAB-XFER-001 v0.1 | Results (runs b and d)

Job `aijob-e00f6k60hkswazcw2c` (Nebius, on-demand L40S, `--splits D,X`, 4h20m cap),
2026-12-16 13:01 to about 17:16 PT. Run a (`aijob-e00ftf9yhd9959rj7t`, spot) was preempted
during the model download and produced no results.

Fit time: QAB arm about 1,280 to 1,380 s, control arm about 720 s.

## Best-choice accuracy (correct / n)

| Split | Rows | Untuned | Control s1/s2/s3 | QAB s1/s2/s3 | Calibration rule |
|---|---|---|---|---|---|
| D | all 192 | 57 | 62 / 59 / 60 | 101 / 108 / 98 | 124 |
| D | resistant 103 | 24 | 30 / 27 / 27 | 36 / 40 / 35 | 65 |
| X | all 704 | 201 | 199 / 217 / 203 | 274 / 276 / 277 | 494 |
| X | resistant 387 | 96 | 96 / 100 / 95 | 122 / 131 / 124 | 263 |

## Pass rule (PROTOCOL.md), QAB minus control, 95% group bootstrap

| Split | Seed | Gain all [CI] | Gain resistant [CI] | Seed passes |
|---|---|---|---|---|
| D | 1 | 0.203 [0.125, 0.292] | 0.058 [-0.076, 0.190] | no |
| D | 2 | 0.255 [0.188, 0.328] | 0.126 [0.019, 0.234] | yes |
| D | 3 | 0.198 [0.130, 0.266] | 0.078 [-0.036, 0.192] | no |
| X | 1 | 0.107 [0.074, 0.145] | 0.067 [0.016, 0.119] | yes |
| X | 2 | 0.084 [0.051, 0.116] | 0.080 [0.039, 0.120] | yes |
| X | 3 | 0.105 [0.075, 0.134] | 0.075 [0.041, 0.106] | yes |

- D: transfer NOT claimed (resistant interval includes zero in seeds 1 and 3).
- X: PASSES. All 3 seeds meet every condition (seed 3 control from run d, aijob-e00etq8kqb7bpx6bp4,
  fit 725 s; run d also re-ran untuned X and matched run b exactly, 201/704).
- `xfer/report.py` on the combined run b and run d log returns `transfer: true` for X and
  `false` for D. The D numbers above reproduce from `receipts/run-b-split-D.log`; the full X log
  is kept with the job receipts and will be added here.

## Against the predictions

- D: predicted a 5 to 15 point gain over control, below the calibration rule. Observed 20 to
  26 points on all rows, still below the rule. The resistant gain shrank by more than half,
  as predicted.
- X: predicted no transfer (within 3 points). Observed 8 to 11 points on all rows and 7 to 8
  on resistant rows in all three seeds. This prediction was wrong.

## Caveats

- The console cuts log lines at 16 KiB, which hid the untuned X line there. The CLI log,
  rejoined from the CLI export, has it: 201/704,
  so the control arm did not hurt the model on X (199 to 217). job.py now logs a hash of the
  test order instead of the ids.
- The job hit its 4h20m cap (the cap counts provisioning time). Only X control seed 3 is
  missing; run d (RUN-D.md) reruns just that arm.
- Every trained arm is still below the no-model calibration rule on every row set.
- One model, answer-only SFT, 72 steps. Not evidence of frontier-level performance.

## Spend

Nebius promo credit went from $9.73 at approval to $1.22 after run d (about $8.50, $0 cash).
