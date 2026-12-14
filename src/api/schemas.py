"""Request / response models. Pydantic validates input and FastAPI turns any
violation into a 422 response that says which field failed and why."""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

MAX_CHARS = 5000
MAX_BATCH = 100

# strip_whitespace first, so "   " counts as empty
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CHARS)]


class ClassifyRequest(BaseModel):
    text: Text = Field(description=f"complaint narrative, 1-{MAX_CHARS} characters")


class BatchRequest(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=MAX_BATCH,
                              description=f"1-{MAX_BATCH} complaint narratives")


class ClassifyResponse(BaseModel):
    issue: str
    probabilities: dict[str, float]
    model_version: str


class BatchResponse(BaseModel):
    results: list[ClassifyResponse]


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_version: str
