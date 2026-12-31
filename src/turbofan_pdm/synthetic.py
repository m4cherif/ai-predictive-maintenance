"""Synthetic C-MAPSS-shaped fixtures for tests and CI.

These numbers are invented. They exercise the code paths and carry provenance
``source: synthetic`` so that the UI and reports label them. They are not NASA data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .io import write_json
from .schema import COLUMNS, SENSORS

_BASE = [518.67, 642, 1590, 1405, 14.62, 21.61, 554, 2388, 9050, 1.3, 47.4, 522, 2388, 8140]
_BASE += [8.43, 0.03, 392, 2388, 100, 39.0, 23.4]
_NOISE = [0, 0.4, 5, 5, 0, 0, 0.7, 0.05, 15, 0, 0.2, 0.6, 0.05, 12, 0.03, 0, 1.2, 0, 0, 0.15, 0.1]
_SIGN = [0, 1, 1, 1, 0, 0, -1, 1, 1, 0, 1, -1, 1, 1, 1, 0, 1, 0, 0, -1, -1]


def make_engine(engine_id: int, life: int, observed: int, rng: np.random.Generator) -> pd.DataFrame:
    cycles = np.arange(1, observed + 1)
    wear = np.exp((cycles - life) / (life / 5))
    base, noise, sign = map(np.asarray, (_BASE, _NOISE, _SIGN))
    drift = 5 * sign * noise * wear[:, None]
    sensors = base + drift + noise * rng.standard_normal((observed, len(SENSORS)))
    settings = np.column_stack(
        [rng.normal(0, 0.002, observed), rng.normal(0, 0.0003, observed), np.full(observed, 100.0)]
    )
    ids = np.full(observed, engine_id)
    return pd.DataFrame(np.column_stack([ids, cycles, settings, sensors]), columns=COLUMNS).astype(
        {"engine_id": int, "cycle": int}
    )


def make_dataset(
    n_train: int = 16, n_test: int = 8, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    train = [make_engine(i, n := int(rng.integers(60, 110)), n, rng) for i in range(1, n_train + 1)]
    test, rul = [], []
    for i in range(1, n_test + 1):
        life = int(rng.integers(60, 110))
        observed = int(rng.integers(20, life - 5))
        test.append(make_engine(i, life, observed, rng))
        rul.append(float(life - observed))
    truth = pd.Series(rul, index=np.arange(1, n_test + 1), name="rul")
    return pd.concat(train, ignore_index=True), pd.concat(test, ignore_index=True), truth


def write_synthetic(raw_dir: Path, seed: int = 0) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    train, test, rul = make_dataset(seed=seed)
    train.to_csv(raw_dir / "train_FD001.txt", sep=" ", header=False, index=False)
    test.to_csv(raw_dir / "test_FD001.txt", sep=" ", header=False, index=False)
    rul.astype(int).to_csv(raw_dir / "RUL_FD001.txt", header=False, index=False)
    provenance = {
        "source": "synthetic",
        "source_url": None,
        "landing_page": None,
        "license_note": "Synthetic test fixture. Not NASA data; results are meaningless.",
    }
    write_json(raw_dir / "provenance.json", provenance)
    return provenance
