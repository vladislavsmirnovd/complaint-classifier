"""Stage 3 — LoRA fine-tuning of Qwen2.5-1.5B as a 9-class sequence classifier.

Written as a plain PyTorch loop (no HF Trainer) so every step is visible:
  tokenise -> batches -> forward -> loss / grad_accum -> backward -> (every grad_accum
  micro-batches) optimizer step -> every half epoch: validation macro-F1 -> keep best.

Model: AutoModelForSequenceClassification puts a linear "score" head (hidden -> 9)
on top of the last token's hidden state. PEFT LoRA adds low-rank adapters to the
attention projections (q, k, v, o); the base weights stay frozen; the score head is
trained fully (modules_to_save).

Devices: CUDA (Colab/Kaggle T4: fp16 autocast + GradScaler), Apple MPS (bf16), CPU.

Usage:
  python src/train_lora.py                 # train, keep best adapter, predict test
  python src/train_lora.py --predict-only  # load saved adapter, predict test split
  python src/train_lora.py --max-steps 20  # quick smoke test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, load_labels, load_split, log_result, path, seed_everything  # noqa: E402
from src.metrics import per_class_f1, summary  # noqa: E402

ADAPTER_DIR = "lora"  # under models_dir


def pick_device() -> tuple[torch.device, torch.dtype, bool]:
    """(device, dtype of frozen base weights, use GradScaler)."""
    if torch.cuda.is_available():
        bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
        return torch.device("cuda"), (torch.bfloat16 if bf16 else torch.float16), not bf16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16, False
    return torch.device("cpu"), torch.float32, False


def load_model(cfg: dict, labels: list[str], device, dtype, adapter: Path | None = None,
               trainable: bool = False):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    lc = cfg["lora"]
    tok = AutoTokenizer.from_pretrained(lc["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    id2label = dict(enumerate(labels))
    model = AutoModelForSequenceClassification.from_pretrained(
        lc["base_model"], num_labels=len(labels), id2label=id2label,
        label2id={l: i for i, l in id2label.items()}, dtype=dtype)
    model.config.pad_token_id = tok.pad_token_id  # needed to find the last real token

    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
        if trainable:
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
    else:
        peft_cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=lc["r"], lora_alpha=lc["alpha"],
                              lora_dropout=lc["dropout"], target_modules=lc["target_modules"])
        model = get_peft_model(model, peft_cfg)
        # Trainable params (LoRA A/B + score head) in fp32 for stable updates.
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    return tok, model.to(device)


def count_params(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total, "share": trainable / total}


def make_loader(tok, texts, y, max_len, batch, shuffle, seed):
    enc = tok(list(texts), truncation=True, max_length=max_len)
    items = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
              "labels": int(y[i]) if y is not None else -1} for i in range(len(texts))]
    order = None
    if not shuffle:  # sort by length for fast inference, remember original order
        order = np.argsort([len(x["input_ids"]) for x in items])
        items = [items[i] for i in order]

    def collate(b):
        # pad to a multiple of 64: only 8 distinct shapes up to 512 tokens. Apple MPS
        # builds and caches a kernel graph per tensor shape; fully dynamic shapes made
        # memory balloon into swap and training ~10x slower.
        out = tok.pad([{k: x[k] for k in ("input_ids", "attention_mask")} for x in b],
                      return_tensors="pt", pad_to_multiple_of=64)
        out["labels"] = torch.tensor([x["labels"] for x in b])
        return out

    g = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch, shuffle=shuffle, collate_fn=collate, generator=g), order


@torch.no_grad()
def predict(model, loader, order, device, dtype, labels):
    model.eval()
    probs = []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            logits = model(**b).logits
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    probs = np.concatenate(probs)
    if order is not None:  # undo length sorting
        unsorted = np.empty_like(probs)
        unsorted[order] = probs
        probs = unsorted
    return np.array(labels)[probs.argmax(1)], probs


def train(cfg, labels, args):
    lc = dict(cfg["lora"])
    if args.micro_batch:  # smaller micro-batch, same effective batch via more accumulation
        lc["per_device_batch_size"] = args.micro_batch
    seed = seed_everything()
    torch.manual_seed(seed)
    device, dtype, use_scaler = pick_device()
    print(f"[lora] device={device} base dtype={dtype} grad_scaler={use_scaler}")

    out_dir = path("models_dir") / ADAPTER_DIR
    start_step = args.resume_step
    if start_step:  # continue from the saved (best) adapter at this step
        last = out_dir / "last"
        src_dir = last if (last / "step.txt").exists() and int((last / "step.txt").read_text()) == start_step \
            else out_dir
        tok, model = load_model(cfg, labels, device, dtype, adapter=src_dir, trainable=True)
        print(f"[lora] resuming from {src_dir.name} adapter at step {start_step} (fresh AdamW state)")
    else:
        tok, model = load_model(cfg, labels, device, dtype)
    if device.type in ("cuda", "mps"):
        # recompute activations in the backward pass instead of storing them:
        # ~30% slower, several times less memory (needed for batch x 512 tokens)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    pc = count_params(model)
    print(f"[lora] trainable params {pc['trainable']:,} of {pc['total']:,} = {pc['share']:.3%}")

    l2i = {l: i for i, l in enumerate(labels)}
    train_df, val_df = load_split("train"), load_split("validation")
    if args.val_limit:
        val_df = val_df.head(args.val_limit)
    if args.train_limit:
        train_df = train_df.sample(n=args.train_limit, random_state=seed)
    tl, _ = make_loader(tok, train_df.narrative, train_df.label.map(l2i).values,
                        lc["max_length"], lc["per_device_batch_size"], True, seed)
    vl, vorder = make_loader(tok, val_df.narrative, None, lc["max_length"],
                             lc["per_device_batch_size"] * 2, False, seed)

    accum = lc["effective_batch_size"] // lc["per_device_batch_size"]
    steps_per_epoch = math.ceil(len(tl) / accum)
    total_steps = args.max_steps or steps_per_epoch * lc["epochs"]
    eval_every = max(1, steps_per_epoch // lc["evals_per_epoch"])
    if args.max_steps:
        eval_every = args.max_steps
    print(f"[lora] {len(train_df):,} train items, micro-batch {lc['per_device_batch_size']} x accum {accum} "
          f"= {lc['effective_batch_size']}; {steps_per_epoch} steps/epoch, {total_steps} total, "
          f"eval every {eval_every} steps")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lc["learning_rate"], weight_decay=0.0)
    warmup = int(0.06 * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warmup) if s < warmup
        else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    out_dir.mkdir(parents=True, exist_ok=True)
    history, best, step, t0 = [], -1.0, 0, time.time()
    if start_step:
        # Same data order as the original run (seeded loader, earlier batches skipped
        # without compute) and the same point on the LR schedule; only Adam's moment
        # estimates start from zero again.
        prev = pd.read_csv(out_dir / "training_log.csv")
        history = prev[prev.step <= start_step].to_dict("records")
        best = float(json.loads((out_dir / "training_config.json").read_text())["best_val_macro_f1"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(start_step):
                sched.step()
        step = start_step
        print(f"[lora] best so far {best:.4f}; lr now {sched.get_last_lr()[0]:.2e}")
    skip_micro, seen = start_step * accum, 0
    model.train()
    running = 0.0
    done = False
    for epoch in range(lc["epochs"]):
        for i, b in enumerate(tl):
            seen += 1
            if seen <= skip_micro:
                continue
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                loss = model(**b).loss / accum
            (scaler.scale(loss) if scaler else loss).backward()
            running += loss.item()
            if (i + 1) % accum != 0 and (i + 1) != len(tl):
                continue
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step <= 3:
                print(f"  step {step}/{total_steps} loss {running / 20:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
                running = 0.0
            if step % eval_every == 0 or step == total_steps:
                pred, _ = predict(model, vl, vorder, device, dtype, labels)
                s = summary(val_df.label, pred, labels)
                rec = {"step": step, "epoch": round(step / steps_per_epoch, 2), **s,
                       "minutes": round((time.time() - t0) / 60, 1)}
                history.append(rec)
                log_result("lora-validation", "qwen2.5-1.5b-lora", "validation", s, step=step)
                print(f"[lora] eval step {step} (epoch {rec['epoch']}): val macro-F1 {s['macro_f1']:.4f} "
                      f"acc {s['accuracy']:.4f}", flush=True)
                if s["macro_f1"] > best:
                    best = s["macro_f1"]
                    model.save_pretrained(out_dir)
                    print(f"[lora] new best -> saved adapter to {out_dir}")
                # keep the latest state too, so a stalled/killed run can be resumed from here
                model.save_pretrained(out_dir / "last")
                (out_dir / "last" / "step.txt").write_text(str(step))
                pd.DataFrame(history).to_csv(out_dir / "training_log.csv", index=False)
                model.train()
            if step >= total_steps:
                done = True
                break
        if done:
            break

    pd.DataFrame(history).to_csv(out_dir / "training_log.csv", index=False)
    (out_dir / "label_map.json").write_text(json.dumps({"labels": labels}, indent=2))
    (out_dir / "training_config.json").write_text(json.dumps({
        **lc, "random_seed": seed, "device": str(device), "base_dtype": str(dtype),
        "grad_accum": accum, "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "warmup_steps": warmup, "scheduler": "linear warmup 6% + linear decay",
        "optimizer": "AdamW (weight_decay 0)", "grad_clip": 1.0,
        "params": pc, "best_val_macro_f1": best,
        "best_step": int(max(history, key=lambda r: r["macro_f1"])["step"]) if history else None,
        "resumed_from_step": start_step or None,
        "train_minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    print(f"[lora] done in {(time.time() - t0) / 60:.1f} min; best val macro-F1 {best:.4f}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def predict_test(cfg, labels):
    lc = cfg["lora"]
    device, dtype, _ = pick_device()
    adapter = path("models_dir") / ADAPTER_DIR
    tok, model = load_model(cfg, labels, device, dtype, adapter=adapter)
    split = cfg["llm"]["eval_split"]
    df = load_split(split)

    # throughput: batched, length-sorted
    loader, order = make_loader(tok, df.narrative, None, lc["max_length"], 16, False, 0)
    t = time.perf_counter()
    pred, probs = predict(model, loader, order, device, dtype, labels)
    batch_s = time.perf_counter() - t
    # latency: one complaint at a time, like an API call (first 200 items, after warm-up)
    lat = []
    single, _ = make_loader(tok, df.narrative.head(201), None, lc["max_length"], 1, False, 0)
    for j, b in enumerate(single):
        t = time.perf_counter()
        predict(model, [b], None, device, dtype, labels)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if j > 0:
            lat.append(time.perf_counter() - t)
    per_item = batch_s / len(df)
    out = pd.DataFrame({"complaint_id": df.complaint_id, "y_true": df.label, "y_pred": pred,
                        "parse_ok": True, "latency_s": per_item})
    pred_dir = ROOT / "report" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(pred_dir / "lora.csv", index=False)
    timing = {"device": str(device), "batch_s_total": batch_s, "batch_s_per_1000": per_item * 1000,
              "single_median_s": float(np.median(lat)), "single_p95_s": float(np.quantile(lat, 0.95))}
    (pred_dir / "lora_timing.json").write_text(json.dumps(timing, indent=2))
    s = summary(df.label, pred, labels)
    log_result("lora", "qwen2.5-1.5b-lora", split, {**s, **timing})
    print(f"[lora] TEST macro-F1 {s['macro_f1']:.4f} | acc {s['accuracy']:.4f} | "
          f"{timing['batch_s_per_1000']:.1f}s per 1,000 (batched on {device})")
    for l, f in per_class_f1(df.label, pred, labels).items():
        print(f"  {f:.3f}  {l}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict-only", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--train-limit", type=int, default=0, help="smoke test: use N train items")
    ap.add_argument("--micro-batch", type=int, default=0, help="override per-device batch (memory)")
    ap.add_argument("--val-limit", type=int, default=0, help="smoke test: use N validation items")
    ap.add_argument("--resume-step", type=int, default=0,
                    help="continue from the adapter saved in models/lora at this step")
    args = ap.parse_args()
    cfg, labels = load_config(), load_labels()
    if not args.predict_only:
        train(cfg, labels, args)
    if not args.max_steps:
        predict_test(cfg, labels)


if __name__ == "__main__":
    main()
