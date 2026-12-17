# Transfer-first task design

Status: working guide for Claude and Codex, 2026-12-16. Not a task approval. Every new task
still needs Pranav's task ID, version and scope approval (AGENTS.md rule 15).

## Why this guide exists

A buyer pays for training data that teaches a skill, not for answers to one generator.
Independent transfer is the evidence: training on family A improves family B that shares a
skill but not a surface. QAB Small did not show it. Study 03B raised best-choice accuracy on
fresh draws of the same 18 designs (223 to 396 of 576), but a ten-line calibration rule got
439, and CompMath and DROP did not move. This guide records what the literature and our own
audits say makes a task set transfer, and the test every new family must pass.

## What the evidence says

1. **Answer-only supervised targets transfer worst.** In a controlled Qwen3-14B study, RL on
   47k math problems improved other reasoning and non-reasoning tasks, while SFT without
   reasoning traces damaged non-reasoning tasks. SFT moved hidden states and token
   distributions much more than RL did. ([Huan et al., arXiv 2507.00432](https://arxiv.org/html/2507.00432v2), Table 1 and Section 5.)
   Study 03B supervised one letter per example. That is the weakest format for transfer.
2. **SFT can transfer when it carries a procedure.** Verified long reasoning traces, even on
   a toy arithmetic game, improved other math and reasoning. The authors credit transferable
   procedures such as backtracking and verification. Short runs understate the effect, and
   small models (1.7B) gain little or lose. ([arXiv 2604.06628](https://arxiv.org/pdf/2604.06628).)
3. **Data scale and method diversity matter.** SFT reached RL-level transfer only after it
   matched RL's rollout count and covered the long tail of solution methods.
   ([arXiv 2611.14912](https://arxiv.org/pdf/2611.14912).)
4. **Transfer follows shared structure.** Across 18 RL post-trained models, in-domain gains
   averaged +2.87 points and out-of-domain changes averaged -3.19. Math and code transferred
   to each other. Neither transferred to knowledge-heavy domains.
   ([Hu et al., arXiv 2506.19733](https://arxiv.org/pdf/2506.19733), Table 2 and Section 4.2.)
5. **Our own audits.** A rule that sees only the five options gets 552 of 1,152 QAB Small
   labels, and readout options always form midpoint pairs. A model can learn that cue. It will
   not transfer, because the cue is specific to one generator.

## Design rules

1. **Name the shared procedure first.** Write the skill as a procedure that two families both
   need, for example "fit a noise model to calibration records, predict the consequence of
   each action, and choose under uncertainty". Then pick family A and family B so that they
   share the procedure and differ in physics, numbers and prompt surface.
2. **The answer must require the procedure.** Run options-only, constant, rehearsal-only and
   swapped-measurement rules before any model run. If any of them gets near the calibration
   rule, redesign. Randomize option geometry so no midpoint, medoid or sort order reveals the
   label.
3. **Grade outcomes, not letters.** Prefer artifact answers (a threshold, a decoder, a pulse
   correction, a test bench) scored by a hidden simulator. Report regret against the best
   action, so near-ties do not count as full misses.
4. **Ship the procedure, not only the answer.** For SFT data, include a verified worked
   solution produced by code (the estimate, the per-action prediction and the choice). For RL,
   keep the verifier deterministic and the reward continuous.
5. **Leave room above the classical rule.** A task where the calibration rule is near optimal
   teaches nothing a lab cannot write in ten lines. Keep only families where the best known
   method leaves a measurable gap, as AGENTS.md rules 2 and 3 require.
6. **Diversity over volume.** Many designs and solution routes per family. Hold out whole
   designs, not only fresh draws.

## The pipeline (every new family)

1. **Card.** Shared procedure, family A, family B, the decision each supports. Pranav approves.
2. **Shortcut audit.** No-model rules on development rows. Stop if any rule ties the procedure.
3. **Splits frozen.** Train on A. Test on held-out designs of A and on all of B. Groups never
   cross splits. Write predictions and the pass rule before any run.
4. **Matched arms.** Untuned, trained on A, and a control trained on matched public quantum
   data with the same updates, batch and supervised tokens. Three seeds.
5. **Score.** Paired group bootstrap. Report full and shortcut-resistant subsets beside every
   no-model rule. Transfer counts only if family B improves over the control in every seed.
6. **Archive.** Job log, adapter checksum, per-item predictions, cost, failures.

QAB-XFER-001 v0.1 (experiments/qab-xfer-001) is the first run of this pipeline on existing
QAB Small rows. Its prediction is no cross-family transfer, because the format is answer-only
and pulse and readout share little computation. A natural follow-up, which needs its own
approval, is the same splits with code-generated worked solutions as targets, which isolates
rule 4.
