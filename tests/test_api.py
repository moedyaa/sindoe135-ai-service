"""Tes HTTP end-to-end lewat FastAPI TestClient.

Butuh `fastapi` dan `httpx` (pip install -r requirements-dev.txt). Tanpa keduanya, file ini dilewati.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_products.json"


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def sample():
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


def item(**overrides):
    data = {"id": 1, "name": "Nugget Ayam", "status": "kritis", "stock": 12, "days_left": 3, "recommended_order": 24}
    data.update(overrides)
    return data


# --------------------------------------------------------------------- umum
def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["llm_configured"] is False


def test_openapi_docs_are_available(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "/recommend-restock" in paths and "/summary" in paths and "/classify" in paths


# ------------------------------------------------------------ /recommend-restock
def test_recommend_restock_with_sample_data(client, sample):
    response = client.post("/recommend-restock", json=sample)
    assert response.status_code == 200
    body = response.json()
    assert body["counts"] == {"kritis": 2, "waspada": 1, "aman": 5}
    assert body["items"][0]["name"] == "Dimsum Ayam"
    assert body["items"][0]["recommended_order"] == 18


def test_missing_field_returns_422(client):
    payload = {"products": [{"id": 1, "name": "Nugget", "daily_sales": [1]}]}
    response = client.post("/recommend-restock", json=payload)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "FIELD_KURANG"
    assert error["details"][0]["field"] == "products.0.stock"


@pytest.mark.parametrize(
    "payload",
    [
        {"products": []},
        {"products": [{"id": 1, "name": "A", "stock": -5}]},
        {"products": [{"id": 1, "name": "A", "stock": "banyak"}]},
        {"products": [{"id": 1, "name": "A", "stock": 1, "daily_sales": [1, -1]}]},
        {"products": [{"id": 1, "name": "A", "stock": 1, "expiry_date": "kemarin"}]},
        {"products": [{"id": 1, "name": "A", "stock": 1}, {"id": 1, "name": "B", "stock": 1}]},
    ],
)
def test_invalid_values_return_400(client, payload):
    response = client.post("/recommend-restock", json=payload)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INPUT_TIDAK_VALID"


def test_broken_json_returns_400(client):
    response = client.post(
        "/recommend-restock", content="{rusak", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INPUT_TIDAK_VALID"


# ------------------------------------------------------------------ /summary
def test_summary_uses_template_when_ai_is_not_configured(client):
    response = client.post("/summary", json={"items": [item()]})
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "template"
    assert body["fallback_reason"] == "llm_not_configured"
    assert "Nugget Ayam" in body["summary"]


def test_summary_accepts_items_from_recommend_restock(client, sample):
    restock = client.post("/recommend-restock", json=sample).json()
    urgent = [i for i in restock["items"] if i["status"] != "aman" or i["expiry_risk"]]
    response = client.post("/summary", json={"items": urgent})
    assert response.status_code == 200
    assert response.json()["source"] == "template"


def test_summary_with_ai(client, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "kunci")
    monkeypatch.setattr("model.genai_summary.LLMClient.chat", lambda self, system, user: "Segera pesan Nugget Ayam 24.")
    response = client.post("/summary", json={"items": [item()]})
    assert response.status_code == 200
    assert response.json()["source"] == "ai"
    assert response.json()["summary"] == "Segera pesan Nugget Ayam 24."


def test_summary_strict_mode_returns_503(client):
    response = client.post("/summary", json={"items": [item()], "allow_fallback": False})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "AI_TIDAK_TERSEDIA"


def test_summary_validation_errors(client):
    assert client.post("/summary", json={}).status_code == 422
    assert client.post("/summary", json={"items": [item(status="genting")]}).status_code == 400


# ------------------------------------------------------------------ /classify
def test_classify_with_sample_data_default_kmeans(client, sample):
    response = client.post("/classify", json={"products": sample["products"]})
    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "kmeans"
    c = body["counts"]
    assert (
        c["fast_moving"] + c["medium_moving"] + c["slow_moving"] + c["non_moving"] + c["insufficient_data"]
        == len(sample["products"])
    )
    by_name = {i["name"]: i for i in body["items"]}
    assert by_name["Sosis Sapi 1kg"]["category"] == "Fast Moving"
    assert by_name["Kentang Goreng 1kg"]["category"] == "Tidak bergerak"
    assert by_name["Sosis Sapi 1kg"]["reason"]


def test_classify_with_threshold_method(client, sample):
    response = client.post("/classify", json={"products": sample["products"], "method": "threshold"})
    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "threshold"
    assert len(body["items"]) == len(sample["products"])
    by_name = {i["name"]: i for i in body["items"]}
    assert by_name["Kentang Goreng 1kg"]["category"] == "Tidak bergerak"


def test_classify_validation_errors(client):
    assert client.post("/classify", json={}).status_code == 422
    assert client.post("/classify", json={"products": []}).status_code == 400
    assert client.post(
        "/classify",
        json={"products": [{"id": 1, "name": "A", "stock": 10}], "method": "acak"},
    ).status_code == 400


def test_classify_with_55_final_ds_products_14d(client):
    from model.classifier import build_daily_sales_payload_from_csv

    data_dir = str(Path(__file__).resolve().parent.parent / "data")
    products_55 = build_daily_sales_payload_from_csv(data_dir, reference_date="2026-11-24", window_days=14)
    response = client.post("/classify", json={"products": products_55, "method": "kmeans"})
    assert response.status_code == 200
    body = response.json()
    assert len(body["items"]) == 55
    assert sum(body["counts"].values()) == 55
    by_id = {i["id"]: i for i in body["items"]}
    assert by_id["P018"]["category"] == "Tidak bergerak"


# ------------------------------------------------------------------- API key
def test_api_key_is_enforced_when_configured(client, monkeypatch, sample):
    monkeypatch.setenv("SERVICE_API_KEY", "rahasia")

    assert client.get("/health").status_code == 200  # health tetap terbuka
    denied = client.post("/recommend-restock", json=sample)
    assert denied.status_code == 401
    assert denied.json()["error"]["code"] == "TIDAK_DIIZINKAN"
    assert client.post("/recommend-restock", json=sample, headers={"X-API-Key": "salah"}).status_code == 401
    assert client.post("/recommend-restock", json=sample, headers={"X-API-Key": "rahasia"}).status_code == 200
    assert client.post("/summary", json={"items": []}).status_code == 401
    assert client.post("/classify", json={"products": sample["products"]}).status_code == 401
    assert client.post("/classify", json={"products": sample["products"]}, headers={"X-API-Key": "rahasia"}).status_code == 200
