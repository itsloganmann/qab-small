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
