"""Model backends behind one interface: predict(texts) -> list of (label, probabilities).

  tfidf : joblib pipeline from `make baseline` (default, milliseconds on CPU)
  lora  : Qwen2.5-1.5B + LoRA adapter (models/lora or a Hugging Face Hub repo id)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class TfidfPredictor:
    name = "tfidf"

    def __init__(self, model_path: str | Path | None = None):
        import joblib
        bundle = joblib.load(model_path or ROOT / "models" / "tfidf.joblib")
        self.pipe = bundle["pipeline"]
        self.labels = list(self.pipe.classes_)
        self.model_version = bundle["model_version"]

    def predict(self, texts: list[str]) -> list[tuple[str, dict[str, float]]]:
        proba = self.pipe.predict_proba(texts)
        return [(self.labels[int(p.argmax())], {l: float(v) for l, v in zip(self.labels, p)}) for p in proba]


class LoraPredictor:
    name = "lora"

    def __init__(self, adapter: str | Path | None = None, batch_size: int = 16):
        import json

        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        adapter = str(adapter or os.environ.get("LORA_ADAPTER", ROOT / "models" / "lora"))
        if Path(adapter).exists():
            cfg = json.loads((Path(adapter) / "training_config.json").read_text())
            self.labels = json.loads((Path(adapter) / "label_map.json").read_text())["labels"]
        else:  # Hub repo id
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(adapter, "training_config.json")).read_text())
            self.labels = json.loads(Path(hf_hub_download(adapter, "label_map.json")).read_text())["labels"]
        if torch.cuda.is_available():
            self.device, dtype = torch.device("cuda"), torch.float16
        elif torch.backends.mps.is_available():
            self.device, dtype = torch.device("mps"), torch.bfloat16
        else:
            self.device, dtype = torch.device("cpu"), torch.float32
        self.tok = AutoTokenizer.from_pretrained(cfg["base_model"])
        base = AutoModelForSequenceClassification.from_pretrained(
            cfg["base_model"], num_labels=len(self.labels), dtype=dtype)
        base.config.pad_token_id = self.tok.pad_token_id
        self.model = PeftModel.from_pretrained(base, adapter).to(self.device).eval()
        self.max_length, self.batch_size, self.dtype = cfg["max_length"], batch_size, dtype
        self.model_version = f"qwen2.5-1.5b-lora-r{cfg['r']}"

    def predict(self, texts: list[str]) -> list[tuple[str, dict[str, float]]]:
        import torch
        out = []
        order = np.argsort([len(t) for t in texts])  # similar lengths per batch = less padding
        probs = np.zeros((len(texts), len(self.labels)), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                idx = order[i:i + self.batch_size]
                enc = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_length,
                               padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float()
                probs[idx] = torch.softmax(logits, -1).cpu().numpy()
        for p in probs:
            out.append((self.labels[int(p.argmax())], {l: float(v) for l, v in zip(self.labels, p)}))
        return out


def load_predictor(backend: str | None = None):
    backend = (backend or os.environ.get("MODEL_BACKEND", "tfidf")).lower()
    if backend == "tfidf":
        return TfidfPredictor(os.environ.get("TFIDF_MODEL"))
    if backend == "lora":
        return LoraPredictor()
    raise ValueError(f"unknown MODEL_BACKEND '{backend}' (expected tfidf or lora)")
