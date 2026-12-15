# Can you pick the answer without the measurements?

15 December 2026 · Training data audit · [Study 03B](03B.md)

A rule that only sees the five options picks **552 of 1,152** training labels (47.92%). This is a shortcut in the published decision set. It does not tell us how Gemma chose its answers.

**Prediction before counting.** A rule that chooses the strongest rehearsal result, falling back to hold on a tie for first when available, will beat always holding. The option geometry alone will beat a uniform guess (20%) on at least one family. Both predictions held on both families.

| Input to the rule | Pulse, 448 decisions | Readout, 704 decisions |
| --- | ---: | ---: |
| Always hold | 112 | 88 |
| Option coordinates alone | 235 | 317 |
| Best rehearsal count | 293 | 301 |
| Matched calibration summary | 378 | 494 |
| Swapped calibration summary, mean hit rate | 47.67% | 26.44% |

The option rule picks the offered vector with the smallest total squared distance to all five offered vectors in their printed coordinates. It sees neither the rehearsal nor the calibration. All 120 orderings of every row picked the same physical option. Shuffling letters cannot remove this cue.

The rehearsal rule breaks ties in A through E order. The matched rule ranks actions with the mean drive or a Gaussian readout fit, using the conventions in the [prompts](../train.jsonl). For the swap, keep the five choices and the target fixed. Replace the summary with each of the seven other groups for the same design and window. The matched rule hits 872/1,152. With mismatched measurements it hits 2,798/8,064. Each decision contributes seven paired comparisons. These are dependent observations.

**Decision.** Keep the training set as a diagnostic. A model needs to beat options alone and a good measurement rule on fresh, held-out workflows. Report the actual operation outcome and stable-case harm alongside choice accuracy. For a training comparison, use the same base checkpoint, match compute across training arms, repeat seeds and pair scores by independent scenario. Keep an untouched test application separate from development.

The audit reads public training rows only. It uses no evaluation labels and does not measure a model, RL training, hardware performance or independent transfer. The [published training study](03B.md) was supervised. Its external quantum training comparison remains pending.

### Reproduce

From the repo root with the [audit script](check_shortcuts.py) and [tests](test_shortcuts.py) in place, run

```sh
uv run --no-project python verify.py
uv run --no-project python results/check_shortcuts.py
uv run --no-project python -m unittest discover -s results -p 'test_shortcuts.py'
```

### Does one design explain the result?

This follow-up uses the same rows as the initial audit. In **all 18 designs**, matched measurements beat swapped measurements and the option rule exceeded the 20% expected from a uniform guess. Matched measurements also beat the option and rehearsal rules in each design.

Across the 1,152 decisions, replacing the option rule with the measurement rule corrected **445** choices and spoiled **125** correct ones. The net gain varied from 5 of 64 on readout 14 to 32 of 64 on pulse 05. The totals hide how much the value of the measurements depends on the design.

Each row covers 64 decisions. Gains and losses compare matched against options on the same decisions. Swapped counts include seven substitutions per decision. These are descriptive comparisons on the training set. They cannot establish a causal effect on a model or transfer to a new workflow.

Run `uv run --no-project python results/design_counts.py` to reproduce this table.

| Design | Options | Rehearsal | Matched | Swapped | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control-pulses-04 | 32 | 35 | 49 | 197/448 | 26 | 9 |
| control-pulses-05 | 26 | 47 | 58 | 209/448 | 34 | 2 |
| control-pulses-07 | 33 | 44 | 56 | 209/448 | 29 | 6 |
| control-pulses-10 | 43 | 40 | 55 | 250/448 | 19 | 7 |
| control-pulses-11 | 30 | 41 | 55 | 188/448 | 30 | 5 |
| control-pulses-12 | 38 | 43 | 54 | 219/448 | 20 | 4 |
| control-pulses-13 | 33 | 43 | 51 | 223/448 | 24 | 6 |
| readout-01 | 21 | 24 | 43 | 102/448 | 28 | 6 |
| readout-02 | 25 | 29 | 49 | 111/448 | 30 | 6 |
| readout-04 | 30 | 27 | 48 | 105/448 | 25 | 7 |
| readout-05 | 30 | 38 | 45 | 145/448 | 23 | 8 |
| readout-06 | 25 | 22 | 45 | 107/448 | 25 | 5 |
| readout-08 | 34 | 30 | 46 | 134/448 | 22 | 10 |
| readout-10 | 31 | 21 | 46 | 129/448 | 22 | 7 |
| readout-11 | 32 | 34 | 48 | 137/448 | 23 | 7 |
| readout-12 | 29 | 25 | 38 | 115/448 | 20 | 11 |
| readout-14 | 34 | 24 | 39 | 122/448 | 18 | 13 |
| readout-15 | 26 | 27 | 47 | 96/448 | 27 | 6 |

[Follow-up](decision-audit.md) examines the calibration rule’s 280 misses and tests whether the short rehearsal can resolve them.
