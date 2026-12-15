PY ?= .venv/bin/python
export PYTHONPATH := $(CURDIR)

.PHONY: help setup download data baseline llm lora lora-status eval ambiguity monitor api api-ensemble docker test all clean

help:
	@echo "setup     create .venv and install pinned dependencies"
	@echo "download  fetch the CFPB narratives archive (~1.4 GB)"
	@echo "data      download (if needed) + filter, label and split -> data/"
	@echo "baseline  TF-IDF + logistic regression -> models/tfidf.joblib"
	@echo "llm       prompted LLMs through Ollama (needs 'ollama serve')"
	@echo "lora      LoRA fine-tune of Qwen2.5-1.5B (GPU / Apple MPS), log -> runs/lora_train.log"
	@echo "lora-status  progress bar, time left and validation scores of the LoRA run"
	@echo "eval      comparison table, bootstrap CIs, error analysis, F1-vs-cost chart"
	@echo "ambiguity one category or two? dataset, LLM run (Ollama), evaluation"
	@echo "monitor   monthly spike monitoring report"
	@echo "api       API + web page at http://localhost:8000 (TF-IDF); api-ensemble = best model"
	@echo "test      run pytest"
	@echo "docker    build the API image"

setup:
	python3.11 -m venv .venv
	$(PY) -m pip install -r requirements.txt

download:
	$(PY) data/download.py

data: download
	$(PY) src/prep.py

baseline:
	$(PY) src/baseline.py

llm:
	$(PY) src/llm_classify.py

lora:
	PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONUNBUFFERED=1 \
		$(PY) src/train_lora.py --micro-batch 4 2>&1 | tee runs/lora_train.log

lora-status:
	@python3 tools/lora_status.py

eval:
	$(PY) src/ensemble.py
	$(PY) src/evaluate.py
	$(PY) src/error_analysis.py
	$(PY) src/gold_eval.py
	$(PY) src/ambiguity_eval.py

ambiguity:
	$(PY) src/ambiguity_data.py
	$(PY) src/ambiguity_llm.py
	$(PY) src/ambiguity_eval.py

monitor:
	$(PY) src/monitor.py

test:
	$(PY) -m pytest -q

api:
	$(PY) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000

api-ensemble:
	MODEL_BACKEND=ensemble $(PY) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000

docker:
	docker build -t complaint-classifier .

all: data baseline llm eval monitor
