"""API tests with FastAPI's TestClient (no server needed).

A tiny TF-IDF model is trained on the fly so the tests do not depend on
`make baseline` having been run."""
import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.api.schemas import MAX_BATCH, MAX_CHARS

TEXTS = ["I was charged a late fee and high interest", "annual fee charged twice interest rate",
         "unauthorized charge on my statement dispute", "merchant charge I did not make fraud",
         "they closed my account without notice", "cannot close my credit card account"] * 3
LABELS = ["Fees or interest", "Fees or interest", "Problem with a purchase shown on your statement",
          "Problem with a purchase shown on your statement", "Closing your account",
          "Closing your account"] * 3


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())]).fit(TEXTS, LABELS)
    path = tmp_path_factory.mktemp("m") / "tfidf.joblib"
    joblib.dump({"pipeline": pipe, "labels": sorted(set(LABELS)), "model_version": "test-tfidf"}, path)
    monkeypatch_module.setenv("MODEL_BACKEND", "tfidf")
    monkeypatch_module.setenv("TFIDF_MODEL", str(path))
    from src.api.main import app
    with TestClient(app) as c:  # context manager runs the start-up (model loading)
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "backend": "tfidf", "model_version": "test-tfidf"}


def test_single_prediction(client):
    r = client.post("/classify", json={"text": "There is an unauthorized charge on my statement"})
    assert r.status_code == 200
    body = r.json()
    assert body["issue"] == "Problem with a purchase shown on your statement"
    assert set(body["probabilities"]) == set(LABELS)
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["model_version"] == "test-tfidf"


def test_batch_ok(client):
    r = client.post("/classify/batch", json={"texts": ["late fee charged", "close my account"]})
    assert r.status_code == 200
    assert [x["issue"] for x in r.json()["results"]] == ["Fees or interest", "Closing your account"]


def test_batch_limit(client):
    assert client.post("/classify/batch", json={"texts": ["fee"] * MAX_BATCH}).status_code == 200
    r = client.post("/classify/batch", json={"texts": ["fee"] * (MAX_BATCH + 1)})
    assert r.status_code == 422
    assert client.post("/classify/batch", json={"texts": []}).status_code == 422


@pytest.mark.parametrize("payload", [
    {"text": ""},                       # empty
    {"text": "   "},                    # whitespace only
    {"text": "x" * (MAX_CHARS + 1)},    # too long
    {},                                 # missing field
    {"text": 123},                      # wrong type
])
def test_invalid_input(client, payload):
    r = client.post("/classify", json=payload)
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"][0] == "body"  # FastAPI explains which field failed


def test_max_length_accepted(client):
    assert client.post("/classify", json={"text": "x" * MAX_CHARS}).status_code == 200


def test_ambiguity_fields(client):
    body = client.post("/classify", json={"text": "late fee charged on my statement"}).json()
    assert body["issues"][0] == body["issue"]
    assert len(body["issues"]) == (2 if body["ambiguous"] else 1)
    assert 0 <= body["second_to_first_ratio"] <= 1


def test_two_issues_rule():
    from src.api.predictor import two_issues
    assert two_issues({"A": 0.5, "B": 0.4, "C": 0.1}, 0.3) == (["A", "B"], True, 0.8)
    issues, amb, ratio = two_issues({"A": 0.9, "B": 0.05, "C": 0.05}, 0.3)
    assert issues == ["A"] and not amb and ratio < 0.3


def test_page_and_info(client):
    assert "Credit card complaint classifier" in client.get("/").text
    assert client.get("/examples/demo.csv").text.startswith("text,label,label2")
    info = client.get("/info").json()
    assert info["backend"] == "tfidf" and 0 < info["ambiguity_tau"] < 1
