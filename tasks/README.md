# Find a QAB Small prompt

[Training file](../train.jsonl) · [Held-out prompts](../eval.jsonl) · [Verify the split](../verify.py) · [How decisions are scored](../results/03B.md)

Choose a design to open its first example in either file. The rows are interleaved. Every design has 64 training decisions and 32 evaluation decisions, grouped in eights. Only the training file contains labels. Use the `prompt` field alone as model input.

| Design | Device condition | Training | Evaluation |
|---|---|---|---|
| `control-pulses-04` | Rotation angle | [64 examples](../train.jsonl#L34) | [32 prompts](../eval.jsonl#L3) |
| `control-pulses-05` | Drive phase | [64 examples](../train.jsonl#L6) | [32 prompts](../eval.jsonl#L2) |
| `control-pulses-07` | Detuning | [64 examples](../train.jsonl#L9) | [32 prompts](../eval.jsonl#L10) |
| `control-pulses-10` | Angle and phase | [64 examples](../train.jsonl#L1) | [32 prompts](../eval.jsonl#L15) |
| `control-pulses-11` | Angle and detuning | [64 examples](../train.jsonl#L25) | [32 prompts](../eval.jsonl#L5) |
| `control-pulses-12` | Phase and detuning | [64 examples](../train.jsonl#L63) | [32 prompts](../eval.jsonl#L27) |
| `control-pulses-13` | Three-axis drive | [64 examples](../train.jsonl#L14) | [32 prompts](../eval.jsonl#L25) |
| `readout-01` | Rotation | [64 examples](../train.jsonl#L3) | [32 prompts](../eval.jsonl#L8) |
| `readout-02` | Offset | [64 examples](../train.jsonl#L58) | [32 prompts](../eval.jsonl#L7) |
| `readout-04` | Unequal noise | [64 examples](../train.jsonl#L17) | [32 prompts](../eval.jsonl#L29) |
| `readout-05` | Correlated noise | [64 examples](../train.jsonl#L15) | [32 prompts](../eval.jsonl#L20) |
| `readout-06` | Rotation and offset | [64 examples](../train.jsonl#L10) | [32 prompts](../eval.jsonl#L64) |
| `readout-08` | Offset and covariance | [64 examples](../train.jsonl#L5) | [32 prompts](../eval.jsonl#L4) |
| `readout-10` | Rotated covariance | [64 examples](../train.jsonl#L2) | [32 prompts](../eval.jsonl#L1) |
| `readout-11` | Channel inversion | [64 examples](../train.jsonl#L46) | [32 prompts](../eval.jsonl#L50) |
| `readout-12` | Phase and gain | [64 examples](../train.jsonl#L38) | [32 prompts](../eval.jsonl#L16) |
| `readout-14` | Asymmetric noise | [64 examples](../train.jsonl#L12) | [32 prompts](../eval.jsonl#L35) |
| `readout-15` | Mixed readout drift | [64 examples](../train.jsonl#L8) | [32 prompts](../eval.jsonl#L9) |

## Read one prompt locally

From the repository root, replace `control-pulses-04` with any ID above. This command reads only the training split and prints the first matching prompt without the label.

```sh
jq -nr --arg id control-pulses-04 'first(inputs | select(.task == $id) | .prompt)' train.jsonl
```

## Where the data comes from

- [Pulse simulator](https://github.com/itsloganmann/quantum-agent-bench-public/blob/dde3485cbabceb2d670d76d98b81675035b0317d/integrations/harbor/followup/operating_windows/fixtures.py#L81) and [readout simulator](https://github.com/itsloganmann/quantum-agent-bench-public/blob/dde3485cbabceb2d670d76d98b81675035b0317d/integrations/harbor/followup/operating_windows/fixtures.py#L146) describe the source designs. QAB Small uses separate simulations and asks for one action per prompt.
- [File checks](../verify.py) verify digests, schema and split separation. The scoring key and held-out outcomes stay private.
- [Study 03B](../results/03B.md) reports held-out scores, transfer results and costs. [The shortcut audit](../results/measurement-audit.md) examines the training data only.

[Back to QAB Small](../README.md)
