# Pranav's work on QAB Small

Everything in this folder is Pranav Reddy's. Logan's work (the tasks, the training and
evaluation files, Study 03B and the audits) stays where it was. [OWNERS.md](../OWNERS.md) maps
every path to its owner.

| Folder | What it is |
|---|---|
| [xfer-001/](xfer-001/) | QAB-XFER-001: does training on QAB Small help on tasks the model never saw? |
| [docs/transfer-first.md](docs/transfer-first.md) | How to design tasks so that training on them transfers |

## The result in one paragraph

We fine-tuned Gemma 4 31B on QAB Small answers only (4-bit LoRA, 72 updates, 3 seeds) and
compared it with the same model trained the same way on 1,152 general quantum-mechanics
questions (the control). **Training only on the 7 pulse designs raised accuracy on the 11
readout designs from 29% (control) to 39%, in all 3 seeds, and by 7 points on questions the
answer options alone cannot answer.** That passes the rule we wrote down before the run.
Training on 15 designs and testing on 3 unseen readout designs gained 22 points, but not
reliably on the shortcut-proof questions, so that test does not pass. Every trained model
is still below the hand-written calibration rule (65 to 70%). Details:
[xfer-001/RESULTS.md](xfer-001/RESULTS.md).

<img src="xfer-001/figures/qab-transfer-card.png" width="720" alt="QAB-XFER-001 results card">

## The pipeline

```mermaid
flowchart LR
    A["train.jsonl<br/>1,152 labeled decisions<br/>18 designs"] --> B["Frozen splits<br/>xfer/splits.py"]
    B --> X["Split X<br/>train 7 pulse designs, 448<br/>test 11 readout designs, 704"]
    B --> D["Split D<br/>train 15 designs, 960<br/>test 3 unseen readout designs, 192"]
    X --> R["Arms, 3 seeds each"]
    D --> R
    R --> U["Untuned<br/>Gemma 4 31B"]
    R --> Q["QAB arm<br/>QLoRA on QAB answers"]
    R --> C["Control arm<br/>QLoRA on 1,152 Nemotron<br/>quantum-mechanics questions"]
    U --> E["Pick one of 5 options<br/>per held-out prompt"]
    Q --> E
    C --> E
    E --> L["XFER lines in the job log<br/>the receipt"]
    L --> S["xfer/report.py<br/>group bootstrap, pass rule"]
    S --> V{"Transfer?"}
```

Both trained arms get the same base model, the same 72 updates of 16 examples, the same
answer format and the same seeds. The only difference is the data, so a gain of QAB over
the control comes from QAB itself.

## The pass rule, decided before the run

```mermaid
flowchart TD
    G["QAB minus control, per seed"] --> A1{"Gain on all questions<br/>at least 5 points?"}
    A1 -- no --> F["No transfer"]
    A1 -- yes --> A2{"95% interval above zero<br/>on all questions?"}
    A2 -- no --> F
    A2 -- yes --> A3{"95% interval above zero on<br/>shortcut-proof questions?"}
    A3 -- no --> F
    A3 -- yes --> P["Seed passes"]
    P --> T{"All 3 seeds pass?"}
    T -- yes --> OK["Transfer claimed"]
    T -- no --> F
```

Shortcut-proof questions are the ones where reading the answer options alone (for example,
picking the middle one of the offered thresholds) does not give the right answer. Intervals
resample whole simulation groups, not single prompts.

## How a run happens

```mermaid
sequenceDiagram
    participant P as Pranav's Mac
    participant N as Nebius serverless job (1 L40S)
    participant H as Hugging Face
    P->>N: submit.sh injects xfer/*.py, checks SHA-256
    N->>H: download Gemma 4 31B (pinned revision) and the control questions
    N->>N: untuned eval, then QLoRA fit and eval per arm and seed
    N-->>P: XFER {json} log lines (nebius ai job logs)
    P->>P: xfer/report.py LOG applies the pass rule
```

Runs so far: run a (spot) was preempted during the download; run b did 11 of 12 fits before
its time cap; run d reran the one missing fit. About $8.50 of promotional credit, $0 cash.

## What we learned for building tasks

- Pulse and readout share one skill: read calibration data, then choose a setting. That
  shared skill is the likely reason training on one helped the other.
- Answer-only training closed about a quarter of the gap between the control and the
  calibration rule on the pulse to readout test (two thirds on unseen designs). Closing the
  rest likely needs worked solutions or rewards from the simulator, not more answer letters.
- More held-out designs would tighten the intervals on Split D. Three designs and 103
  shortcut-proof questions were too few to call it.

## Reproduce

```sh
cd pranav/xfer-001
uv run --no-project --with pytest python -m pytest -q tests      # splits, baselines, scorer
uv run --no-project python xfer/report.py receipts/run-b-split-D.log  # Split D verdict
NEBIUS_PROJECT_ID=... NEBIUS_SUBNET_ID=... ./submit.sh            # the GPU run (about 4 h)
```
