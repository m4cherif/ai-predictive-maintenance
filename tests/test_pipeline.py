import pandas as pd
import pytest

from turbofan_pdm import dataset, pipeline
from turbofan_pdm.artifacts import ArtifactError, ArtifactStore
from turbofan_pdm.io import read_json
from turbofan_pdm.service import FleetService


def test_selection_uses_cv_only(trained_cfg):
    root = trained_cfg.paths.artifacts_dir
    selection = read_json(root / "selection.json")
    cv = read_json(root / "cv" / "cv.json")["results"]
    best = min((r for r in cv.values() if r["primary"]), key=lambda r: r["metrics"]["rmse"])
    assert selection["selected"] == best["id"]
    assert selection["test_set_used"] is False


def test_training_and_selection_never_read_ground_truth(trained_cfg, tmp_path, monkeypatch):
    paths = trained_cfg.paths.model_copy(update={"artifacts_dir": tmp_path})
    cfg = trained_cfg.model_copy(update={"paths": paths})

    def forbidden(*_):
        raise AssertionError("ground truth was read before final evaluation")

    monkeypatch.setattr(dataset, "load_ground_truth", forbidden)
    monkeypatch.setattr(dataset, "load_test", forbidden)
    pipeline.cross_validate(cfg)
    pipeline.select(cfg)
    pipeline.train_final(cfg)


def test_test_evaluation_requires_selection(trained_cfg, tmp_path):
    paths = trained_cfg.paths.model_copy(update={"artifacts_dir": tmp_path})
    cfg = trained_cfg.model_copy(update={"paths": paths})
    with pytest.raises(ArtifactError, match="precede test evaluation"):
        pipeline.evaluate_test(cfg)
    with pytest.raises(ArtifactError, match="selection must be completed"):
        pipeline.train_final(cfg)


def test_cached_cv_is_reused_only_for_same_config(trained_cfg):
    changed = trained_cfg.model_copy(update={"seed": 99})
    assert pipeline.config_hash(changed) != pipeline.config_hash(trained_cfg)


def test_service_never_loads_ground_truth(trained_cfg, monkeypatch):
    monkeypatch.setattr(
        dataset, "load_ground_truth", lambda *_: pytest.fail("operational code read ground truth")
    )
    service = FleetService(trained_cfg)
    service.fleet_summary()
    service.plan(trained_cfg.maintenance)
    service.predictions(1)


def test_operational_prediction_matches_evaluated_prediction(service):
    perf = service.performance()
    engines = service.engines()["engines"]
    for row, value in zip(engines, perf["predicted"][service.selected], strict=True):
        assert row["predicted_rul"] == pytest.approx(value, abs=0.01)


def test_shap_contributions_sum_to_prediction(service):
    history = service.fleet[service.fleet["engine_id"] == 1]
    e = service.explain(1)
    total = e["baseline"] + sum(c["contribution"] for c in e["contributions"])
    assert total + e["other_contribution"] == pytest.approx(e["prediction"], abs=1e-3)
    raw = service.model("xgboost")[1].predict(history)[-1]
    assert max(e["prediction"], 0) == pytest.approx(raw, abs=0.01)
    by_source = sum(s["contribution"] for s in e["by_source"])
    assert e["baseline"] + by_source == pytest.approx(e["prediction"], abs=1e-3)


def test_error_bands_cover_expected_share():
    oof = pd.DataFrame({"rul": range(1000), "m": [x + (x % 21) - 10 for x in range(1000)]})
    bands = pipeline.error_bands(oof, "m")
    lows_highs = [pipeline.apply_band(p, bands) for p in oof["m"].clip(lower=0)]
    covered = [lo <= t <= hi for t, (lo, hi) in zip(oof["rul"], lows_highs, strict=True)]
    assert 0.75 <= sum(covered) / len(covered) <= 0.9


def test_missing_artifacts_raise(tmp_path):
    with pytest.raises(ArtifactError, match="not found"):
        ArtifactStore(tmp_path)


def test_modified_artifact_is_refused(tmp_path, trained_cfg):
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(trained_cfg.paths.artifacts_dir, root)
    target = root / "models" / "ridge" / "model.joblib"
    target.write_bytes(target.read_bytes() + b"x")
    store = ArtifactStore(root)
    with pytest.raises(ArtifactError, match="integrity"):
        store.verify("models/ridge")
    with pytest.raises(ArtifactError, match="not listed"):
        store.verify("../../secrets")


def test_gap_and_late_tables_match_direct_calculation():
    from turbofan_pdm.report import gap_table, late_table

    perf = {
        "selected": "m",
        "models": [{"id": "m", "label": "M", "rul_cap": 100}],
        "actual": [10.0, 40.0, 110.0],
        "predicted": {"m": [22.0, 37.0, 100.0]},
    }
    oof = pd.DataFrame({"rul": [50.0, 200.0], "m": [53.0, 100.0]})
    gap = gap_table(perf, oof)
    assert "| Share with RUL above 100 | 50% | 33% |" in gap
    assert "| RMSE, RUL up to 100 | 3.00 | 8.75 |" in gap
    assert "| RMSE, RUL above 100 | 100.00 | 10.00 |" in gap
    late = late_table(perf)
    assert "| 0–25 | 1 | 1 | 1 | 12.0 cycles |" in late
    assert "| 26–50 | 1 | 0 | 0 | 0.0 cycles |" in late
    assert "| All | 3 | 1 | 1 | 12.0 cycles |" in late
