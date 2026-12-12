from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info():
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["zone"] == "DK1"
    assert all(body["information_constraint_audit"].values())


def test_forecast_returns_every_hour():
    r = client.get("/forecast", params={"delivery_date": "2024-06-12", "scenario": "renewables"})
    assert r.status_code == 200
    body = r.json()
    assert body["n_hours"] == 24
    assert "day_metrics" in body


def test_forecast_rejects_dates_without_data():
    r = client.get("/forecast", params={"delivery_date": "2030-01-01"})
    assert r.status_code == 404


def test_forecast_rejects_unknown_scenario():
    r = client.get("/forecast", params={"delivery_date": "2024-06-12", "scenario": "magic"})
    assert r.status_code == 422
