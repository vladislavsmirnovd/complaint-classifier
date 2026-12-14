PY ?= .venv/bin/python
export PYTHONPATH := $(CURDIR)

.PHONY: help setup download data baseline llm lora-eval eval monitor api docker test all clean

help:
	@echo "setup     create .venv and install pinned dependencies"
	@echo "download  fetch the CFPB narratives archive (~1.4 GB)"
	@echo "data      download (if needed) + filter, label and split -> data/"
	@echo "baseline  TF-IDF + logistic regression -> models/tfidf.joblib"
	@echo "llm       prompted LLMs through Ollama (needs 'ollama serve')"
	@echo "eval      comparison table, bootstrap CIs, error analysis, F1-vs-cost chart"
	@echo "monitor   monthly spike monitoring report"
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

eval:
	$(PY) src/evaluate.py
	$(PY) src/error_analysis.py

monitor:
	$(PY) src/monitor.py

test:
	$(PY) -m pytest -q

api:
	$(PY) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000

docker:
	docker build -t complaint-classifier .

all: data baseline llm eval monitor
