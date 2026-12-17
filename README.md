<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/emula-on-dark.svg">
  <img src="brand/emula-on-light.svg" width="162" alt="Emula Labs">
</picture>

# QAB Small

Can a model use calibration measurements to choose a better pulse or readout setting? Each task offers five actions, including keeping the current setting.

[tasks/](tasks/) contains 18 Harbor training packages. Each has 64 decisions from [train.jsonl](train.jsonl), for 1,152 in total. The 576 [evaluation prompts](eval.jsonl) use separate simulations of the same designs. Their answers are withheld.

```sh
harbor run -p tasks/control-pulses-04 -a oracle
```

The [post-training study](results/03B.md) reports held-out results and costs. The [measurement audit](results/measurement-audit.md) examines what can be inferred from the training inputs alone.

The [transfer test](pranav/README.md) checks whether training on some designs helps on designs the model never saw. [OWNERS.md](OWNERS.md) shows who owns each folder.

## Source

Logan Mann and Pranav Reddy, Quantum Agent Bench. Adapted from the [operating-window generators, version 2](https://github.com/itsloganmann/quantum-agent-bench-public/tree/dde3485cbabceb2d670d76d98b81675035b0317d/integrations/harbor/followup/operating_windows) with new simulated conditions and one decision per prompt. The files here contain only QAB Small examples. Follow the source links in the methods for the external datasets and their terms.
