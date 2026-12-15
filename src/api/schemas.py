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
    issue: str = Field(description="the most likely category")
    issues: list[str] = Field(description="1 category, or 2 when the complaint is ambiguous")
    ambiguous: bool = Field(description="True when the second category is almost as likely")
    second_to_first_ratio: float = Field(description="p(second) / p(first); ambiguous when >= tau")
    probabilities: dict[str, float]
    model_version: str


class InfoResponse(BaseModel):
    backend: str
    model_version: str
    labels: list[str]
    ambiguity_tau: float


class BatchResponse(BaseModel):
    results: list[ClassifyResponse]


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_version: str
