from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from return_risk.api import MAX_BODY_BYTES, Version, create_app
from return_risk.data import load_contract
from return_risk.features import FEATURE_VERSION


CONTRACT = Path(__file__).resolve().parents[1] / "eval" / "api_cases.jsonl"
VALID_INPUT = {"price": 24.5, "rrp": 35.0, "color_code": "1000", "size_code": "M"}


class StubPredictor:
    version = Version(
        model_version="fixture-v1", registry_version="fixture", run_id="fixture", feature_version=FEATURE_VERSION,
    )

    def __init__(self, result=0.8):
        self.result = result
        self.calls = 0

    def predict(self, item):
        self.calls += 1
        return self.result


def test_health_and_version():
    predictor = StubPredictor()
    with TestClient(create_app(predictor)) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ready"}
        assert client.get("/version").json() == predictor.version.model_dump()


@pytest.mark.parametrize("case", load_contract(CONTRACT), ids=lambda case: case["id"])
def test_input_contract(case):
    predictor = StubPredictor()
    with TestClient(create_app(predictor)) as client:
        response = client.post("/predict", json=case["input"])
    payload = response.json()
    assert response.status_code == case["expected_status"]
    assert payload["request_id"] == response.headers["x-request-id"]
    if response.status_code == 200:
        assert payload["model_version"] == predictor.version.model_version
        assert payload["predicted_return"] is True
        assert payload["return_probability"] == 0.8
        assert predictor.calls == 1
    else:
        assert predictor.calls == 0
        assert "synthetic-id" not in response.text
        assert "<invalid>" not in response.text


def test_empty_and_oversized_inputs_never_call_model():
    predictor = StubPredictor()
    with TestClient(create_app(predictor)) as client:
        assert client.post("/predict").status_code == 422
        response = client.post("/predict", content=b"x" * (MAX_BODY_BYTES + 1))
    assert response.status_code == 413
    assert response.json()["request_id"] == response.headers["x-request-id"]
    assert predictor.calls == 0


def test_no_release_is_unavailable(monkeypatch):
    monkeypatch.delenv("MODEL_RELEASE_DIR", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/version").json() is None
        assert client.post("/predict", json=VALID_INPUT).status_code == 503


def test_invalid_model_output_is_unavailable():
    with TestClient(create_app(StubPredictor(result=float("nan")))) as client:
        response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 503
    assert response.json()["error"] == "Prediction unavailable"
