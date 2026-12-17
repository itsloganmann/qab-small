"""GPU job for QAB-XFER-001 v0.1. One process runs every arm, split and seed.

Arms: untuned base, QAB answer-only SFT, and a format-matched control (answer-only SFT on
Nemotron-SFT-Science-v2 quantum mechanics multiple-choice questions). Each trained arm gets
the same number of updates, batch size and supervised tokens (one letter plus end of turn).
Results go to stdout as `XFER {json}` lines so that the job log is the receipt.
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xfer.control import INSTRUCTION, control_rows  # noqa: E402
from xfer.splits import LETTERS, SPLITS, fetch, load, split  # noqa: E402

MODEL = "google/gemma-4-31B-it"
REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"
TARGETS = [r"q_proj", r"k_proj", r"v_proj", r"o_proj", r"gate_proj", r"up_proj", r"down_proj"]


def emit(kind: str, **payload) -> None:
    print("XFER", json.dumps({"kind": kind, "t": round(time.time(), 1), **payload}), flush=True)


def chat(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )


def letter_ids(tokenizer, letters: str) -> list[int]:
    ids = []
    for letter in letters:
        tokens = tokenizer.encode(letter, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"Letter {letter} is not one token")
        ids.append(tokens[0])
    return ids


@torch.no_grad()
def predict(model, tokenizer, prompts: list[str], batch: int) -> list[str]:
    """Choose the option letter with the highest next-token logit. No sampling."""
    model.eval()
    ids = letter_ids(tokenizer, LETTERS)
    tokenizer.padding_side = "left"
    out = []
    for start in range(0, len(prompts), batch):
        texts = [chat(tokenizer, p) for p in prompts[start:start + batch]]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        logits = model(**enc).logits[:, -1, ids]
        out.extend(LETTERS[i] for i in logits.argmax(-1).tolist())
    return out


def examples(tokenizer, rows: list[dict], end: str) -> list[tuple[list[int], int]]:
    """Token ids for prompt plus target, and the index where supervision starts."""
    out = []
    for row in rows:
        prefix = tokenizer.encode(chat(tokenizer, row["prompt"]), add_special_tokens=False)
        target = tokenizer.encode(row["answer"] + end, add_special_tokens=False)
        out.append((prefix + target, len(prefix)))
    return out


def train(model, data, seed: int, steps: int, micro: int, accum: int, lr: float, pad: int):
    """One QLoRA fit. Fixed update count; data cycles in a seeded order."""
    rng = random.Random(seed)
    order = []
    while len(order) < steps * micro * accum:
        block = list(range(len(data)))
        rng.shuffle(block)
        order.extend(block)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    def factor(step: int) -> float:
        if step < 5:
            return (step + 1) / 5
        progress = (step - 5) / max(1, steps - 5)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    model.train()
    losses = []
    cursor = 0
    for step in range(steps):
        total = 0.0
        for _ in range(accum):
            chunk = [data[i] for i in order[cursor:cursor + micro]]
            cursor += micro
            width = max(len(t) for t, _ in chunk)
            ids = torch.full((len(chunk), width), pad)
            labels = torch.full((len(chunk), width), -100)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for row, (tokens, start) in enumerate(chunk):
                ids[row, :len(tokens)] = torch.tensor(tokens)
                labels[row, start:len(tokens)] = torch.tensor(tokens[start:])
                mask[row, :len(tokens)] = 1
            batch = {"input_ids": ids, "attention_mask": mask, "labels": labels}
            out = model(**{k: v.to(model.device) for k, v in batch.items()}, use_cache=False)
            loss = out.loss / accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(round(total, 4))
    return losses


def load_model(args):
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if args.tiny:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(args.model, revision=args.revision)
        text = config.text_config
        text.num_hidden_layers, text.hidden_size, text.intermediate_size = 2, 64, 128
        text.num_attention_heads, text.num_key_value_heads = 2, 1
        text.head_dim = text.global_head_dim = 32
        text.layer_types = ["sliding_attention", "full_attention"]
        torch.manual_seed(0)
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.float32)
    else:
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, revision=args.revision, quantization_config=quant,
            dtype=torch.bfloat16, device_map={"": 0},
        )
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--control-file", default=None)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--arms", default="qab,control", help="rerun only missing arms")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--steps", type=int, default=72)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="Dry run: cap rows per set")
    ap.add_argument("--tiny", action="store_true", help="CPU dry run with a random tiny model")
    args = ap.parse_args(argv)

    from peft import LoraConfig, get_peft_model

    rows = load(fetch(Path(args.data)))
    model, tokenizer = load_model(args)
    end = "<turn|>" if "<turn|>" in tokenizer.get_vocab() else tokenizer.eos_token
    n_ctrl = args.steps * args.micro * args.accum
    ctrl_path = Path(args.control_file) if args.control_file else None
    control = control_rows(min(n_ctrl, args.limit or n_ctrl), ctrl_path)
    emit("start", model=args.model, revision=args.revision, seeds=args.seeds,
         steps=args.steps, batch=args.micro * args.accum, control_rows=len(control), end=end)

    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
                      target_modules=r".*language_model.*\.(" + "|".join(TARGETS) + r")")
    torch.manual_seed(0)
    model = get_peft_model(model, lora, adapter_name="init")
    emit("adapter", trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    pad = tokenizer.pad_token_id
    for name in args.splits.split(","):
        train_rows, test_rows = split(rows, name)
        if args.limit:
            train_rows, test_rows = train_rows[:args.limit], test_rows[:args.limit]
        prompts = [r["prompt"] for r in test_rows]
        with model.disable_adapter():
            preds = predict(model, tokenizer, prompts, args.eval_batch)
        # Nebius cuts log lines at 16 KiB, so log a hash of the test order, not the ids.
        order = hashlib.sha256(",".join(r["id"] for r in test_rows).encode()).hexdigest()
        emit("pred", split=name, arm="untuned", seed=0, n=len(test_rows), ids_sha256=order,
             preds="".join(preds))
        arms = args.arms.split(",")
        sets = {}
        if "qab" in arms:
            sets["qab"] = examples(tokenizer, train_rows, end)
        if "control" in arms:
            sets["control"] = examples(tokenizer, control, end)
        for seed in [int(s) for s in args.seeds.split(",") if s]:
            for arm, data in sets.items():
                tag = f"{name}_{arm}_{seed}"
                torch.manual_seed(seed)
                model.add_adapter(tag, lora)
                model.set_adapter(tag)
                began = time.time()
                losses = train(model, data, seed, args.steps, args.micro, args.accum, args.lr, pad)
                fit = round(time.time() - began, 1)
                preds = predict(model, tokenizer, prompts, args.eval_batch)
                emit("pred", split=name, arm=arm, seed=seed, fit_seconds=fit, losses=losses,
                     preds="".join(preds))
                model.set_adapter("init")
                model.delete_adapter(tag)
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
    emit("done")


if __name__ == "__main__":
    main()
