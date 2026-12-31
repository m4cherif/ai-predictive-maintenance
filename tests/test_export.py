import json

import pytest
from app.main import create_app
from fastapi.testclient import TestClient

from turbofan_pdm.export import export_static


@pytest.fixture(scope="module")
def exported(trained_cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    return out, export_static(trained_cfg, out)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_export_is_complete_and_labelled(exported, service):
    out, info = exported
    assert info["data_source"] == "synthetic" and "Precomputed" in info["note"]
    assert info["files"] == len(list(out.rglob("*.json"))) - 1
    for engine_id in service.engine_ids:
        for part in ("sensors", "predictions", "anomalies", "explanation"):
            assert (out / "engines" / str(engine_id) / f"{part}.json").exists()


def test_export_equals_live_api(exported, trained_cfg):
    out, _ = exported
    with TestClient(create_app(trained_cfg)) as client:
        pairs = {
            "meta.json": "/meta",
            "engines/by-model/lstm.json": "/engines?model=lstm",
            "engines/2/predictions.json": "/engines/2/predictions",
            "models/performance.json": "/models/performance",
        }
        for file, route in pairs.items():
            assert _read(out / file) == client.get(f"/api/v1{route}").json()


def test_export_refuses_foreign_directory(trained_cfg, tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(RuntimeError, match="refusing"):
        export_static(trained_cfg, tmp_path)
    assert (tmp_path / "keep.txt").exists()
