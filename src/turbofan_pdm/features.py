"""Causal feature engineering.

Every value at cycle t depends only on that engine's rows at cycles <= t. Column
selection is learned from training engines and stored in :class:`FeatureSpec`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import FeatureConfig
from .dataset import low_information_columns
from .schema import CYCLE, ID, SENSORS, SETTINGS

STATS = {
    "mean": "rolling mean",
    "std": "rolling standard deviation",
    "min": "rolling minimum",
    "max": "rolling maximum",
    "delta": "change since previous cycle",
    "slope": "rolling linear trend per cycle",
    "drift": "rolling mean minus the engine's own early-life mean",
}


@dataclass(frozen=True)
class FeatureSpec:
    """Learned column selection plus window sizes. Contains no engine identifiers."""

    sensors: list[str]
    settings: list[str]
    window: int
    baseline_cycles: int

    @classmethod
    def fit(
        cls, train: pd.DataFrame, cfg: FeatureConfig, near_constant_share: float
    ) -> FeatureSpec:
        low = low_information_columns(train, SETTINGS + SENSORS, near_constant_share)
        drop = {*low["constant"], *low["near_constant"]}
        return cls(
            sensors=[s for s in SENSORS if s not in drop],
            settings=[s for s in SETTINGS if s not in drop],
            window=cfg.window,
            baseline_cycles=cfg.baseline_cycles,
        )

    @property
    def names(self) -> list[str]:
        per_sensor = [f"{s}_{stat}" for stat in STATS for s in self.sensors]
        return [CYCLE, *self.settings, *self.sensors, *per_sensor]

    @property
    def sequence_columns(self) -> list[str]:
        return [CYCLE, *self.settings, *self.sensors]

    def to_dict(self) -> dict:
        return asdict(self)


def rolling_slope(x: np.ndarray, window: int) -> np.ndarray:
    """Least-squares slope over the trailing ``window`` rows (fewer at the start; 0 at row 0)."""
    n = len(x)
    out = np.zeros_like(x, dtype=float)
    if n < 2:
        return out
    x = x - x[0]  # offset by the first observation for numerical stability; slope is invariant
    t = np.arange(n, dtype=float)[:, None]
    zero = np.zeros((1, x.shape[1]))
    csum = np.vstack([zero, np.cumsum(x, axis=0)])
    ctsum = np.vstack([zero, np.cumsum(t * x, axis=0)])
    end = np.arange(1, n + 1)
    start = np.maximum(end - window, 0)
    m = (end - start).astype(float)
    sx = csum[end] - csum[start]
    stx = ctsum[end] - ctsum[start]
    mean_t = (start + end - 1) / 2.0
    var_t = m * (m**2 - 1) / 12.0
    ok = m > 1
    out[ok] = (stx[ok] - mean_t[ok, None] * sx[ok]) / var_t[ok, None]
    return out


def _engine_features(values: np.ndarray, spec: FeatureSpec) -> list[np.ndarray]:
    roll = pd.DataFrame(values).rolling(spec.window, min_periods=1)
    mean = roll.mean().to_numpy()
    delta = np.vstack([np.zeros((1, values.shape[1])), np.diff(values, axis=0)])
    # Expanding mean that freezes after ``baseline_cycles`` rows, so it never looks ahead.
    counts = np.minimum(np.arange(1, len(values) + 1), spec.baseline_cycles)
    baseline = (np.cumsum(values, axis=0) / np.arange(1, len(values) + 1)[:, None])[counts - 1]
    return [
        mean,
        roll.std(ddof=0).to_numpy(),
        roll.min().to_numpy(),
        roll.max().to_numpy(),
        delta,
        rolling_slope(values, spec.window),
        mean - baseline,
    ]


def build_features(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Feature matrix aligned row by row with ``df`` (engine rows contiguous, cycle-ordered)."""
    blocks = []
    for _, group in df.groupby(ID, sort=False):
        values = group[spec.sensors].to_numpy(float)
        context = group[[CYCLE, *spec.settings]].to_numpy(float)
        blocks.append(np.hstack([context, values, *_engine_features(values, spec)]))
    return pd.DataFrame(np.vstack(blocks), columns=spec.names, index=df.index)


def feature_label(name: str) -> dict[str, str | None]:
    """Split a feature name into its source column and statistic for display."""
    base, _, stat = name.rpartition("_")
    if stat in STATS and base in SENSORS:
        return {"source": base, "statistic": STATS[stat]}
    return {"source": name, "statistic": "current value"}
