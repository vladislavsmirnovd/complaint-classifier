"""Show the progress of a LoRA training run from its log.

Reads the log written by `make lora` (runs/lora_train.log by default) and prints
a progress bar, the time left, the validation results so far and the current phase.

    python tools/lora_status.py              # one snapshot
    python tools/lora_status.py --watch 30   # refresh every 30 s (Ctrl+C to quit)
    python tools/lora_status.py --log path/to/other.log

Standard library only, so it runs with any python3.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = ROOT / "runs" / "lora_train.log"

STEP = re.compile(r"step (\d+)/(\d+) loss ([\d.]+) lr ([\d.e+-]+) ([\d.]+) min")
EVAL = re.compile(r"eval step (\d+) \(epoch ([\d.]+)\): val macro-F1 ([\d.]+) acc ([\d.]+)")
DONE = re.compile(r"done in ([\d.]+) min; best val macro-F1 ([\d.]+)")
TEST = re.compile(r"TEST macro-F1 ([\d.]+) \| acc ([\d.]+)")
EVAL_EVERY = re.compile(r"eval every (\d+) steps")


def bar(frac: float, width: int = 40) -> str:
    full = int(frac * width)
    return "█" * full + "░" * (width - full)


def fmt_min(m: float) -> str:
    h, mm = divmod(int(round(m)), 60)
    return f"{h} h {mm:02d} min" if h else f"{mm} min"


def training_alive() -> bool:
    out = subprocess.run(["pgrep", "-f", "src/train_lora.py"], capture_output=True, text=True)
    return bool(out.stdout.strip())


def snapshot(log: Path) -> str:
    if not log.exists():
        return f"No log at {log}. Start training with `make lora`."
    text = log.read_text(errors="replace")
    steps = [tuple(map(float, m.groups())) for m in STEP.finditer(text)]
    evals = [tuple(map(float, m.groups())) for m in EVAL.finditer(text)]
    done, test = DONE.search(text), TEST.search(text)
    every = EVAL_EVERY.search(text)
    alive = training_alive()
    age_min = (time.time() - log.stat().st_mtime) / 60

    lines = [f"LoRA training — log: {log}", ""]
    if not steps:
        lines.append("Loading the model, no steps yet.")
        return "\n".join(lines)

    step, total, loss, lr, elapsed = steps[-1]
    frac = step / total
    lines.append(f"[{bar(frac)}] {frac:6.1%}  step {int(step)}/{int(total)}")

    # Speed from the last ~100 logged steps (more robust than the whole run).
    ref = next((s for s in steps if s[0] >= step - 100 and s[0] >= 20), steps[0])
    min_per_step = (elapsed - ref[4]) / (step - ref[0]) if step > ref[0] else elapsed / step
    left_steps = total - step
    n_evals_left = 0
    if every:
        k = int(every.group(1))
        n_evals_left = sum(1 for s in range(int(step) + 1, int(total) + 1) if s % k == 0)
        n_evals_left += 0 if int(total) % k == 0 else 1  # final eval at the end
    eval_min = 5.0  # one validation pass on 3,000 texts takes ~5 min on the M5
    eta = left_steps * min_per_step + n_evals_left * eval_min + (10 if not test else 0)  # test run ~10 min

    lines.append(f"elapsed {fmt_min(elapsed)} | {min_per_step * 60:.0f} s/step | "
                 f"train loss {loss:.3f} | lr {lr:.2e}")
    if done:
        lines.append(f"training finished in {fmt_min(float(done.group(1)))}, "
                     f"best val macro-F1 {float(done.group(2)):.4f}")
    else:
        finish = time.strftime("%H:%M", time.localtime(time.time() + eta * 60))
        lines.append(f"time left ≈ {fmt_min(eta)} (finish ≈ {finish}, incl. "
                     f"{n_evals_left} validation pass(es) and the test run)")

    if evals:
        lines += ["", "validation (3,000 complaints from 2024; TF-IDF baseline = 0.602):"]
        best = max(e[2] for e in evals)
        for s, ep, f1, acc in evals:
            mark = "  ← best, saved" if f1 == best else ""
            lines.append(f"  epoch {ep:<4} step {int(s):>4}: macro-F1 {f1:.4f}  acc {acc:.4f}{mark}")

    lines.append("")
    if test:
        lines.append(f"TEST: macro-F1 {float(test.group(1)):.4f}  acc {float(test.group(2)):.4f} — all done")
    elif done:
        phase = "predicting the test set"
        lines.append(f"phase: {phase}")
    elif step >= total:
        lines.append("phase: final validation pass")
    else:
        lines.append("phase: training")

    if not alive and not test:
        lines.append(f"WARNING: no train_lora.py process found; log last updated {age_min:.0f} min ago "
                     "(crashed or stopped?)")
    elif not test:
        # A new line is expected every 20 steps (plus a validation pass now and then).
        expected = 20 * min_per_step + eval_min
        if not done and age_min > 2 * expected:
            lines.append(f"STALLED? process alive but no new line for {age_min:.0f} min "
                         f"(expected one every ~{expected:.0f} min). Check memory: "
                         "`sysctl vm.swapusage`, Activity Monitor → Memory.")
        else:
            lines.append(f"process alive; log last updated {age_min:.1f} min ago")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--watch", type=int, metavar="SEC", help="refresh every SEC seconds")
    args = ap.parse_args()
    if not args.watch:
        print(snapshot(args.log))
        return
    try:
        while True:
            os.system("clear")
            print(snapshot(args.log))
            print(f"\nrefreshing every {args.watch} s — Ctrl+C to quit")
            time.sleep(args.watch)
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
