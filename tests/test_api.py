import pytest
from fastapi.testclient import TestClient

from serving.app import app
from src.config import MODEL_PATH

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run `python -m src.train` first")

RECORD = {"customerID": "api-1", "tenure": 2, "MonthlyCharges": 95.0, "TotalCharges": 190.0,
          "Contract": "Month-to-month", "InternetService": "Fiber optic",
          "PaymentMethod": "Electronic check"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict_valid(client):
    r = client.post("/predict", json=RECORD)
    assert r.status_code == 200
    body = r.json()
    assert body["customerID"] == "api-1" and 0 <= body["churn_probability"] <= 1
    assert body["model_used"] == "model" and "X-Process-Time-ms" in r.headers


def test_predict_rejects_malformed(client):
    r = client.post("/predict", json=RECORD | {"tenure": -1, "extra": 1})
    assert r.status_code == 422
    fields = {d["field"] for d in r.json()["details"]}
    assert {"tenure", "extra"} <= fields


def test_unseen_category_warns_not_fails(client):
    body = client.post("/predict", json=RECORD | {"PaymentMethod": "UPI"}).json()
    assert any("unseen category" in w for w in body["warnings"])


def test_batch_endpoint(client):
    r = client.post("/predict/batch", json={"records": [RECORD, RECORD | {"customerID": "api-2"}]})
    assert r.status_code == 200 and r.json()["n_records"] == 2


def test_fallback_mode(client, monkeypatch):
    monkeypatch.setenv("CHURN_FORCE_FALLBACK", "1")
    assert client.get("/health").json()["status"] == "degraded"
    assert client.post("/predict", json=RECORD).json()["model_used"] == "heuristic_fallback"
