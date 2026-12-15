"""Full fine-tuning of an encoder classifier (default: ModernBERT-base, 149M params).

Unlike the LoRA run (a 1.5B decoder with a small adapter), every weight of a much
smaller *encoder* model is trained. Encoders read the text in both directions and
are built for classification, so they are cheap enough to train on far more data
(the whole 2018-2023 pool instead of 20,000 complaints).

    python src/train_encoder.py --train-size 100000 --epochs 2
    python src/train_encoder.py --train-size 4000 --epochs 1 --val-limit 1000   # pilot / speed check

Choices are made on validation only. Outputs (models/encoder/):
    best model weights, training_log.csv, probs_validation.npy, probs_test.npy
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, load_labels, load_split, log_result, path, seed_everything  # noqa: E402
from src.metrics import summary  # noqa: E402
from src.train_lora import make_loader, pick_device, predict  # noqa: E402


def train_pool(n: int, seed: int) -> pd.DataFrame:
    """n complaints from the 2018-2023 train window, proportional to the class mix."""
    cfg = load_config()
    df = pd.read_parquet(path("processed"))
    w = cfg["splits"]["train"]
    df = df[(df.date_received >= w["start"]) & (df.date_received <= w["end"])]
    if n >= len(df):
        return df.reset_index(drop=True)
    return (df.groupby("label").sample(frac=n / len(df), random_state=seed)
              .sample(frac=1, random_state=seed).reset_index(drop=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--train-size", type=int, default=100_000)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--out", default="encoder")
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed = seed_everything()
    torch.manual_seed(seed)
    labels = load_labels()
    l2i = {l: i for i, l in enumerate(labels)}
    device, dtype, _ = pick_device()
    out = path("models_dir") / args.out
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i).to(device)
    if device.type in ("cuda", "mps"):
        # recompute activations in the backward pass: much less memory for 512-token batches
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_df = train_pool(args.train_size, seed)
    val_df = load_split("validation").reset_index()
    if args.val_limit:
        val_df = val_df.head(args.val_limit)
    tl, _ = make_loader(tok, train_df.narrative, train_df.label.map(l2i).values, args.max_length, args.batch, True, seed)
    vl, vorder = make_loader(tok, val_df.narrative, None, args.max_length, args.batch * 2, False, seed)

    total = math.ceil(len(tl) * args.epochs)
    eval_every = max(1, len(tl) // args.evals_per_epoch)
    warmup = int(0.06 * total)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    print(f"[enc] {args.model} on {device}; {len(train_df):,} train items, batch {args.batch}, "
          f"{len(tl)} steps/epoch, {total} total, eval every {eval_every}", flush=True)

    history, best, step, t0, running = [], -1.0, 0, time.time(), 0.0
    model.train()
    while step < total:
        for b in tl:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            running += loss.item(); step += 1
            if step % 50 == 0:
                print(f"  step {step}/{total} loss {running / 50:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
                running = 0.0
            if step % eval_every == 0 or step == total:
                pred, probs = predict(model, vl, vorder, device, dtype, labels)
                s = summary(val_df.label, pred, labels)
                history.append({"step": step, "epoch": round(step / len(tl), 2), **s,
                                "minutes": round((time.time() - t0) / 60, 1)})
                print(f"[enc] eval step {step} (epoch {step / len(tl):.2f}): val macro-F1 {s['macro_f1']:.4f} "
                      f"acc {s['accuracy']:.4f}", flush=True)
                if s["macro_f1"] > best:
                    best = s["macro_f1"]
                    model.save_pretrained(out); tok.save_pretrained(out)
                    np.save(out / "probs_validation.npy", probs)
                    print("[enc] new best -> saved", flush=True)
                pd.DataFrame(history).to_csv(out / "training_log.csv", index=False)
                model.train()
            if step >= total:
                break

    (out / "train_config.json").write_text(json.dumps({**vars(args), "best_val_macro_f1": best,
                                                        "train_minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    log_result("encoder-validation", f"{args.model.split('/')[-1]}-{len(train_df)}", "validation",
               {"macro_f1": best}, train_size=len(train_df), epochs=args.epochs)
    print(f"[enc] done; best val macro-F1 {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
