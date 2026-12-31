"""Checks on locally trained FD001 artifacts. Skipped where they do not exist (CI)."""

import numpy as np
import pytest

from turbofan_pdm import dataset
from turbofan_pdm.config import load_config
from turbofan_pdm.metrics import regression_metrics
from turbofan_pdm.service import FleetService

pytestmark = pytest.mark.real_artifacts
CFG = load_config()
if not (CFG.paths.artifacts_dir / "manifest.json").exists():
    pytest.skip("FD001 artifacts have not been trained", allow_module_level=True)


@pytest.fixture(scope="module")
def real():
    return FleetService(CFG)


def test_dataset_files_match_recorded_checksums():
    dataset.verify_files(CFG.paths.raw_dir)


def test_reported_metrics_can_be_recomputed(real):
    """Recompute test metrics from raw text files and freshly loaded models."""
    raw = CFG.paths.raw_dir
    test = dataset.read_cmapss(raw / "test_FD001.txt")
    truth = np.loadtxt(raw / "RUL_FD001.txt")
    last = (test["engine_id"] != test["engine_id"].shift(-1)).to_numpy()
    reported = {m["id"]: m["test"] for m in real.performance()["models"]}
    for key in real.model_ids:
        metrics = regression_metrics(truth, real.model(key)[1].predict(test)[last])
        for name in ("mae", "rmse", "r2", "nasa_score"):
            assert metrics[name] == pytest.approx(reported[key][name], rel=1e-3)


def test_expected_fd001_shape(real):
    info = real.dataset_info()
    assert info["train"]["rows"] == 20631 and info["test"]["rows"] == 13096
    assert info["train"]["engines"] == info["test"]["engines"] == 100
    assert info["provenance"]["source"] == "nasa"


def test_oof_endpoints_and_folds_are_grouped(real):
    import pandas as pd

    oof = pd.read_csv(CFG.paths.artifacts_dir / "cv" / "oof.csv")
    assert (oof.groupby("engine_id")["fold"].nunique() == 1).all()
    assert oof["engine_id"].nunique() == 100
