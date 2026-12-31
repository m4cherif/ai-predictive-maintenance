import pytest
from app.main import create_app
from app.settings import Settings
from fastapi.testclient import TestClient

from turbofan_pdm.config import load_config
from turbofan_pdm.schema import SENSORS, SETTINGS

SETTINGS_OFF = Settings(serve_frontend=False)


@pytest.fixture(scope="module")
def client(trained_cfg):
    with TestClient(create_app(trained_cfg, SETTINGS_OFF)) as c:
        yield c


def test_health_and_meta(client):
    health = client.get("/api/v1/health").json()
    assert health["ready"] and health["data_source"] == "synthetic"
    meta = client.get("/api/v1/meta").json()
    assert {m["id"] for m in meta["models"]} == {
        "median",
        "ridge",
        "random_forest",
        "xgboost",
        "lstm",
    }


@pytest.mark.parametrize(
    "path",
    [
        "/dataset",
        "/fleet/summary",
        "/engines",
        "/engines/1",
        "/engines/1/sensors",
        "/engines/1/predictions",
        "/engines/1/anomalies",
        "/engines/1/explanation",
        "/anomalies",
        "/explanations/global",
        "/models/performance",
    ],
)
def test_read_endpoints(client, path):
    response = client.get(f"/api/v1{path}")
    assert response.status_code == 200, response.text


def test_only_performance_exposes_ground_truth(client):
    for path in ("/engines", "/engines/1", "/engines/1/predictions", "/fleet/summary"):
        assert "actual" not in client.get(f"/api/v1{path}").text
    assert "actual" in client.get("/api/v1/models/performance").json()


@pytest.mark.parametrize(
    ("path", "status", "code"),
    [
        ("/engines/9999", 404, "engine_not_found"),
        ("/engines/9999/sensors", 404, "engine_not_found"),
        ("/engines/0", 422, "validation_error"),
        ("/engines/abc", 422, "validation_error"),
        ("/engines?model=../../etc/passwd", 404, "model_not_found"),
        ("/nope", 404, "http_error"),
    ],
)
def test_structured_errors(client, path, status, code):
    response = client.get(f"/api/v1{path}")
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def _history(service, engine=1):
    rows = service.fleet[service.fleet["engine_id"] == engine]
    return [
        {"cycle": int(r["cycle"]), "settings": list(r[SETTINGS]), "sensors": list(r[SENSORS])}
        for _, r in rows.iterrows()
    ]


@pytest.mark.parametrize("model", ["ridge", "xgboost", "lstm"])
def test_live_prediction_matches_fleet_prediction(client, service, model):
    body = {"model": model, "history": _history(service)}
    live = client.post("/api/v1/predict", json=body).json()
    listed = client.get(f"/api/v1/engines/1?model={model}").json()
    assert live["predicted_rul"] == pytest.approx(listed["predicted_rul"], abs=0.02)
    assert live["anomaly_score"] == pytest.approx(listed["anomaly_score"], abs=1e-4)


def test_predict_rejects_bad_histories(client, service):
    history = _history(service)
    post = lambda h: client.post("/api/v1/predict", json={"history": h})  # noqa: E731
    gap = post(history[:3] + history[4:])
    assert gap.status_code == 422 and gap.json()["error"]["code"] == "invalid_history"
    assert post([]).status_code == 422
    assert post([{**history[0], "sensors": [1.0]}]).status_code == 422
    assert post([{**history[0], "extra": 1}]).status_code == 422


def test_plan_and_scenarios(client):
    rules = {"capacity_per_period": 1}
    plan = client.post("/api/v1/maintenance/plan", json={"rules": rules}).json()
    assert plan["assumptions"]["capacity_per_period"] == 1
    assert all(p["engines"] == 1 for p in plan["periods"])
    body = {"scenarios": [{"name": "A", "rules": rules}, {"name": "B", "rules": {}}]}
    result = client.post("/api/v1/maintenance/scenarios", json=body).json()
    assert [s["name"] for s in result["scenarios"]] == ["A", "B"]
    csv = client.post("/api/v1/maintenance/plan.csv", json={"rules": rules})
    assert csv.headers["content-type"].startswith("text/csv")
    assert len(csv.text.strip().splitlines()) == plan["summary"]["queued"] + 1


def test_plan_validation(client):
    bad = {"rules": {"critical_rul": 80, "high_rul": 50}}
    response = client.post("/api/v1/maintenance/plan", json=bad)
    assert response.status_code == 422
    assert "critical_rul < high_rul" in response.json()["error"]["details"][0]["message"]


def test_degraded_without_artifacts(tmp_path):
    cfg = load_config("configs/ci.yaml", root=tmp_path)
    with TestClient(create_app(cfg, SETTINGS_OFF)) as c:
        health = c.get("/api/v1/health").json()
        assert health["status"] == "degraded" and not health["ready"]
        response = c.get("/api/v1/engines")
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "artifacts_unavailable"


def test_openapi_document(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/v1/predict" in paths and "/api/v1/maintenance/plan" in paths
