"""Stage 2 — prompted LLMs through Ollama (zero-shot and few-shot).

Every call is logged to runs/<model>__<prompt>__<split>.jsonl with the prompt, raw
output, parse status, latency and token counts (Constitution §14). Runs are
resumable: complaint IDs already in the log are skipped.

Ollama's structured output (`format` = JSON schema with an enum of the labels)
constrains decoding so the answer must be {"issue": <one of the labels>}. Anything
that still fails to parse counts as a wrong answer (INVALID), never dropped.

Usage:
  python src/llm_classify.py                                  # frozen prompts, all models, eval split
  python src/llm_classify.py --split prompt_dev --prompt zero_shot --models qwen2.5:7b
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, load_labels, load_split, log_result, path  # noqa: E402
from src.metrics import INVALID, summary  # noqa: E402

PROMPTS = ("zero_shot", "few_shot")


def slug(model: str) -> str:
    return model.replace(":", "-").replace("/", "_")


def label_definitions() -> str:
    """Lines '- <label>: <definition>' from prompts/label_definitions.md."""
    text = (path("prompts_dir") / "label_definitions.md").read_text()
    return "\n".join(l for l in text.splitlines() if l.startswith("- "))


def few_shot_examples(max_chars: int) -> str:
    ex = pd.read_csv(path("prompts_dir") / "few_shot_examples.csv")
    blocks = []
    for _, r in ex.iterrows():
        blocks.append(f'Complaint: """{r.narrative[: max_chars // 2]}"""\nAnswer: {{"issue": "{r.label}"}}')
    return "\n\n".join(blocks)


def build_prompt(template: str, text: str, defs: str, examples: str, max_chars: int) -> str:
    # The complaint goes LAST so the fixed prefix is identical for every call and
    # Ollama can reuse its KV cache for it.
    return (template.replace("{label_definitions}", defs)
                    .replace("{examples}", examples)
                    .replace("{complaint}", text[:max_chars]))


def schema(labels: list[str]) -> dict:
    return {"type": "object",
            "properties": {"issue": {"type": "string", "enum": labels}},
            "required": ["issue"]}


def parse(raw: str, labels: list[str]) -> tuple[str, str]:
    """Return (label, status). status: ok | bad_json | not_a_label | empty."""
    if not raw or not raw.strip():
        return INVALID, "empty"
    try:
        val = json.loads(raw).get("issue")
    except (json.JSONDecodeError, AttributeError):
        return INVALID, "bad_json"
    if val in labels:
        return val, "ok"
    return INVALID, "not_a_label"


def call_ollama(model: str, prompt: str, labels: list[str], cfg: dict) -> dict:
    llm = cfg["llm"]
    t = time.perf_counter()
    r = requests.post(f"{llm['ollama_url']}/api/generate", timeout=llm["timeout_s"], json={
        "model": model,
        "prompt": prompt,
        "format": schema(labels),
        "stream": False,
        "options": {"temperature": llm["temperature"], "seed": cfg["random_seed"],
                    "num_ctx": llm["num_ctx"]},
    })
    latency = time.perf_counter() - t
    r.raise_for_status()
    js = r.json()
    return {"raw": js.get("response", ""), "latency_s": latency,
            "tokens_in": js.get("prompt_eval_count"), "tokens_out": js.get("eval_count"),
            "ollama_total_s": (js.get("total_duration") or 0) / 1e9}


def run(model: str, prompt_name: str, split: str, cfg: dict, labels: list[str],
        template_path: Path | None = None, tag: str = "") -> pd.DataFrame:
    df = load_split(split)
    max_chars = cfg["llm"]["max_chars"]
    template_path = template_path or path("prompts_dir") / f"{prompt_name}.txt"
    template = template_path.read_text()
    defs = label_definitions()
    examples = few_shot_examples(max_chars) if "{examples}" in template else ""

    runs_dir = path("runs_dir")
    runs_dir.mkdir(parents=True, exist_ok=True)
    name = f"{slug(model)}__{prompt_name}{tag}__{split}"
    log_path = runs_dir / f"{name}.jsonl"
    done = {}
    if log_path.exists():
        for line in log_path.open():
            rec = json.loads(line)
            done[rec["complaint_id"]] = rec
    todo = df[~df.complaint_id.isin(done)]
    print(f"[llm] {name}: {len(df)} items, {len(done)} already logged, {len(todo)} to run")

    with log_path.open("a") as f:
        for i, row in enumerate(todo.itertuples(), 1):
            prompt = build_prompt(template, row.narrative, defs, examples, max_chars)
            try:
                res = call_ollama(model, prompt, labels, cfg)
                pred, status = parse(res["raw"], labels)
            except Exception as e:  # timeout / server error: logged and counted as wrong
                res = {"raw": "", "latency_s": None, "tokens_in": None, "tokens_out": None,
                       "error": repr(e)}
                pred, status = INVALID, "call_error"
            rec = {"complaint_id": int(row.complaint_id), "model": model, "prompt": prompt_name + tag,
                   "split": split, "temperature": cfg["llm"]["temperature"], "prompt_text": prompt,
                   **res, "parsed": pred, "parse_status": status, "y_true": row.label}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[rec["complaint_id"]] = rec
            if i % 50 == 0 or i == len(todo):
                lat = [r["latency_s"] for r in done.values() if r.get("latency_s")]
                print(f"  {i}/{len(todo)}  median latency {pd.Series(lat).median():.2f}s", flush=True)

    recs = [done[c] for c in df.complaint_id]
    out = pd.DataFrame({
        "complaint_id": df.complaint_id.values,
        "y_true": df.label.values,
        "y_pred": [r["parsed"] for r in recs],
        "parse_ok": [r["parse_status"] == "ok" for r in recs],
        "latency_s": [r["latency_s"] for r in recs],
        "tokens_in": [r["tokens_in"] for r in recs],
        "tokens_out": [r["tokens_out"] for r in recs],
    })
    s = summary(out.y_true, out.y_pred, labels)
    s["median_latency_s"] = float(out.latency_s.median())
    print(f"[llm] {name}: macro-F1 {s['macro_f1']:.4f} | acc {s['accuracy']:.4f} | "
          f"invalid {s['invalid_rate']:.1%} | median latency {s['median_latency_s']:.2f}s")
    stage = "llm-prompt-dev" if split == "prompt_dev" else "llm"
    log_result(stage, f"{model} {prompt_name}{tag}", split, s)
    return out


def main() -> None:
    cfg = load_config()
    labels = load_labels()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=cfg["llm"]["models"])
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS))
    ap.add_argument("--split", default=cfg["llm"]["eval_split"])
    ap.add_argument("--template", type=Path, help="alternative template file (prompt dev)")
    ap.add_argument("--tag", default="", help="suffix for variant names during prompt dev")
    args = ap.parse_args()

    pred_dir = ROOT / "report" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        for p in args.prompts:
            out = run(model, p, args.split, cfg, labels, args.template, args.tag)
            if args.split == cfg["llm"]["eval_split"]:
                out.to_csv(pred_dir / f"{slug(model)}__{p}.csv", index=False)


if __name__ == "__main__":
    main()
