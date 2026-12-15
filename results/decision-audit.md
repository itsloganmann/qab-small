# When would a second look help?

15 December 2026. Retrospective analysis of [training decisions](../train.jsonl) at d88ef99. The [first audit](measurement-audit.md) found that the calibration rule recovered 872 of 1,152 labels. This follow-up asks where the other 280 went.

## Predictions before counting

I have seen the family totals, the earlier audit and sample rows. I expect the runner-up under the calibration rule to recover more than half the missed labels in each family. I also expect more misses in the half with smaller gaps between the top two estimates in each design. Count ties at the split separately. Check whether the rehearsal count can actually resolve the mistakes by using it to select one of those two choices. I expect that change to spoil more correct choices than it fixes. Report the result even if it fails.

Separately, two pairs of proposed changes in a sample readout decision shared a midpoint. I expect this pattern in most readout rows. Count it in both families. Do not infer that the midpoint is the true answer.

## Findings

The runner-up was the labeled answer in **217 of 280 misses**. That is the opportunity if someone could choose perfectly between the top two. The small rehearsal sample could not do that. Trusting it to break disagreements **fixed 98 choices and spoiled 217**, reducing correct decisions from 872 to 753. The two counts of 217 describe different decisions.

| Family | Decisions | Rule correct | Runner-up correct | Both missed | Rehearsal fixed | Rehearsal spoiled | Revised correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pulse | 448 | 378 | 63 | 7 | 30 | 77 | 331 |
| Readout | 704 | 494 | 154 | 56 | 68 | 140 | 422 |
| Total | 1,152 | 872 | 217 | 63 | 98 | 217 | 753 |

The override lost ground in 17 of 18 designs. Readout 05 was the exception, with nine fixes and seven losses. All three ranking predictions held overall. No labels were used to select the two actions or break ties.

### Where to look first

Within each design, sort the 64 decisions by the gap between the two highest calibration estimates. The closer half contained 204 misses in 576 decisions. The wider half contained 76 in 576. In 17 designs the closer half had more errors. Readout 10 tied at nine each. No top-score or median-split ties occurred. Each half here consists entirely of training decisions. Neither half is the 576-decision evaluation set.

| Family | Misses in closer half | Misses in wider half |
| --- | ---: | ---: |
| Pulse | 57 / 224 | 13 / 224 |
| Readout | 147 / 352 | 63 / 352 |

Small estimated gaps identify uncertainty about which label wins. They cannot show how many operations a different choice would save. The training file omits outcomes for the alternatives. Recover those paired outcomes before assigning extra training weight to close calls. A handful of costly misses could matter more than hundreds of near ties.

### A clue in the options

In all 704 readout decisions the four changes could be split into two pairs with the same midpoint to printed precision. None of the 448 pulse decisions met that check. We checked all three pairings. The two vector sums had to agree within 0.00002 in each coordinate, allowing four rounding errors of 0.000005. This symmetry survives shuffling. It does not establish that the center is optimal, that the label leaks or that a model relied on it.

## Method and limits

Rank the five choices with the [existing estimator](check_shortcuts.py). For pulses it scores the mean corrected drive. For readout it uses the Gaussian fit. Resolve equal estimates in A through E order. Compare the top two using rehearsal passes for pulses or total rehearsal correct across both preparations for readout. Keep the first choice on a rehearsal tie. Each group contains eight related decisions. Results are descriptive. This analysis measures neither a model nor transfer. It uses no evaluation prompts or test labels.

Run from the repository root. The [tests](test_decision_audit.py) independently recompute the rankings with the full pulse fidelity expression and a normal cumulative distribution function. They check every design against the audit.

```sh
uv run --no-project python results/decision_audit.py
uv run --no-project python -m unittest discover -s results
```
