"""Shared fixtures. Trained artifacts here come from SYNTHETIC data and a tiny config."""

from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")

from turbofan_pdm.config import PROJECT_ROOT, load_config
from turbofan_pdm.pipeline import run_all
from turbofan_pdm.synthetic import make_dataset


@pytest.fixture(scope="session")
def frames():
    return make_dataset(n_train=10, n_test=6, seed=3)


@pytest.fixture(scope="session")
def ci_cfg(tmp_path_factory):
    return load_config(PROJECT_ROOT / "configs" / "ci.yaml", root=tmp_path_factory.mktemp("proj"))


@pytest.fixture(scope="session")
def trained_cfg(ci_cfg):
    run_all(ci_cfg)
    return ci_cfg


@pytest.fixture(scope="session")
def service(trained_cfg):
    from turbofan_pdm.service import FleetService

    return FleetService(trained_cfg)
