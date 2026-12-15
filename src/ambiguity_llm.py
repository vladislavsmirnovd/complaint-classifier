"""Ask a local LLM (Ollama) for a primary category and, only if the complaint is
genuinely ambiguous, a secondary one.

Structured output: {"primary": <label>, "secondary": <label or "None">}, both enums, so
the answer always parses. Every call is logged to runs/ambiguity__<model>.jsonl
(prompt, raw answer, latency); the run is resumable.

Usage:
  python src/ambiguity_llm.py                     # llama3.1:8b, prompt v2, whole set
  python src/ambiguity_llm.py --split dev --prompt ambiguity --limit 100   # prompt v1 on dev
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ambiguity_data import OUT as SET_PATH  # noqa: E402
from src.common import ROOT, load_config, load_labels, path  # noqa: E402
from src.llm_classify import build_prompt, label_definitions, slug  # noqa: E402

NONE = "None"


def schema(labels: list[str]) -> dict:
    return {"type": "object",
            "properties": {"decision": {"type": "string", "enum": ["one", "two"]},
                           "primary": {"type": "string", "enum": labels},
                           "secondary": {"type": "string", "enum": labels + [NONE]}},
            "required": ["primary", "secondary"]}


def p_two(logprobs: list[dict]) -> float | None:
    """P("two") / (P("one") + P("two")) at the decision token: a continuous ambiguity score.

    The hard one/two answer of an LLM is badly calibrated (it flips between "almost
    always two" and "almost never two" with small wording changes), so the score is
    thresholded instead, with the threshold tuned on dev like for the classifiers."""
    for pos in logprobs:
        if pos.get("token", "").strip() in ("one", "two"):
            lp = {d["token"].strip(): d["logprob"] for d in pos.get("top_logprobs", [])}
            a, b = lp.get("one", -30.0), lp.get("two", -30.0)
            return float(1 / (1 + math.exp(a - b)))
    return None


def schema_for(prompt_name: str, labels: list[str]) -> dict:
    s = schema(labels)
    if prompt_name == "ambiguity":  # v1 has no decision field
        s["properties"].pop("decision")
    else:
        s["required"] = ["decision", "primary", "secondary"]
    return s


def ask(model: str, prompt: str, labels: list[str], cfg: dict, prompt_name: str = "ambiguity") -> dict:
    llm = cfg["llm"]
    t = time.perf_counter()
    r = requests.post(f"{llm['ollama_url']}/api/generate", timeout=llm["timeout_s"], json={
        "model": model, "prompt": prompt, "format": schema_for(prompt_name, labels), "stream": False,
        "logprobs": True, "top_logprobs": 10,
        "options": {"temperature": 0, "seed": cfg["random_seed"], "num_ctx": llm["num_ctx"]}})
    r.raise_for_status()
    js = r.json()
    out = {"raw": js.get("response", ""), "latency_s": time.perf_counter() - t,
           "p_two": p_two(js.get("logprobs") or [])}
    try:
        ans = json.loads(out["raw"])
        p, s = ans.get("primary"), ans.get("secondary", NONE)
        out["primary"] = p if p in labels else None
        out["secondary"] = s if s in labels and s != p and ans.get("decision", "two") == "two" else NONE
    except json.JSONDecodeError:
        out["primary"], out["secondary"] = None, NONE
    return out


def main() -> None:
    cfg, labels = load_config(), load_labels()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--prompt", default="ambiguity_v2", help="prompt file in prompts/ (without .txt)")
    ap.add_argument("--limit", type=int, default=None, help="first N items only (prompt development)")
    args = ap.parse_args()

    df = pd.read_parquet(SET_PATH)
    if args.split != "all":
        df = df[df.split == args.split]
    if args.limit:
        df = df.head(args.limit)
    template = (path("prompts_dir") / f"{args.prompt}.txt").read_text()
    defs = label_definitions()
    tag = "" if args.prompt == "ambiguity" else f"__{args.prompt}"
    log = path("runs_dir") / f"ambiguity__{slug(args.model)}{tag}.jsonl"
    log.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["complaint_id"]: json.loads(l) for l in log.open()} if log.exists() else {}
    todo = df[~df.complaint_id.isin(done)]
    print(f"[amb-llm] {args.model}: {len(df)} items, {len(todo)} to run", flush=True)
    with log.open("a") as f:
        for i, r in enumerate(todo.itertuples(), 1):
            prompt = build_prompt(template, r.narrative, defs, "", cfg["llm"]["max_chars"])
            try:
                res = ask(args.model, prompt, labels, cfg, args.prompt)
            except Exception as e:  # logged; counted as a wrong single answer
                res = {"raw": "", "latency_s": None, "primary": None, "secondary": NONE, "error": repr(e)}
            rec = {"complaint_id": int(r.complaint_id), "model": args.model, "prompt_text": prompt, **res}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[rec["complaint_id"]] = rec
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)

    full = pd.read_parquet(SET_PATH)
    rows = [{"complaint_id": c, "primary": done[c]["primary"], "secondary": done[c]["secondary"],
             "p_two": done[c].get("p_two"), "latency_s": done[c]["latency_s"]}
            for c in full.complaint_id if c in done]
    out = pd.DataFrame(rows)
    dest = ROOT / "report" / "predictions" / f"ambiguity_llm_{slug(args.model)}{tag}.csv"
    out.to_csv(dest, index=False)
    print(f"[amb-llm] {len(out)} answers, {(out.secondary != NONE).mean():.1%} with a secondary -> {dest}")


if __name__ == "__main__":
    main()
