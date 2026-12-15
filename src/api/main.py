"""FastAPI service: POST /classify, POST /classify/batch, GET /health, GET /info,
and a web page at / to try the model on one complaint or check it on a CSV file.

Backend chosen by env var MODEL_BACKEND: tfidf (default), lora or ensemble.
Run: uvicorn src.api.main:app --port 8000   then open http://localhost:8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from src.api.predictor import load_predictor, two_issues
from src.api.schemas import (BatchRequest, BatchResponse, ClassifyRequest, ClassifyResponse,
                             HealthResponse, InfoResponse)

STATIC = Path(__file__).with_name("static")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = load_predictor()  # load once at start-up, not per request
    yield
    state.clear()


app = FastAPI(title="CFPB credit card complaint classifier", version="1.1.0", lifespan=lifespan)


def _classify(texts: list[str]) -> list[ClassifyResponse]:
    p = state["predictor"]
    out = []
    for label, probs in p.predict(texts):
        issues, amb, ratio = two_issues(probs, p.tau)
        out.append(ClassifyResponse(issue=label, issues=issues, ambiguous=amb,
                                    second_to_first_ratio=round(ratio, 4),
                                    probabilities={k: round(v, 4) for k, v in probs.items()},
                                    model_version=p.model_version))
    return out


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/examples/demo.csv", include_in_schema=False)
def demo_csv() -> FileResponse:
    return FileResponse(STATIC / "demo.csv", media_type="text/csv")


@app.get("/info", response_model=InfoResponse)
def info() -> InfoResponse:
    p = state["predictor"]
    return InfoResponse(backend=p.name, model_version=p.model_version,
                        labels=list(p.labels), ambiguity_tau=p.tau)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    p = state.get("predictor")
    return HealthResponse(status="ok" if p else "loading", backend=getattr(p, "name", "-"),
                          model_version=getattr(p, "model_version", "-"))


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> ClassifyResponse:
    return _classify([req.text])[0]


@app.post("/classify/batch", response_model=BatchResponse)
def classify_batch(req: BatchRequest) -> BatchResponse:
    return BatchResponse(results=_classify(req.texts))
