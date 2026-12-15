# When would a second look help?

15 December 2026. Retrospective analysis of [training decisions](../train.jsonl) at d88ef99. The [first audit](measurement-audit.md) found that the calibration rule recovered 872 of 1,152 labels. This follow-up asks where the other 280 went.

## Predictions before counting

I have seen the family totals, the earlier audit and sample rows. I expect the runner-up under the calibration rule to recover more than half the missed labels in each family. I also expect more misses in the half with smaller gaps between the top two estimates in each design. Count ties at the split separately. Check whether the rehearsal count can actually resolve the mistakes by using it to select one of those two choices. I expect that change to spoil more correct choices than it fixes. Report the result even if it fails.

Separately, two pairs of proposed changes in a sample readout decision shared a midpoint. I expect this pattern in most readout rows. Count it in both families. Do not infer that the midpoint is the true answer.
