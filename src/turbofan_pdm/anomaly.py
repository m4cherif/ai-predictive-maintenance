"""Isolation Forest over smoothed sensor readings.

Reference population: the first ``reference_cycles`` cycles of training engines, when
the dataset description says engines operate normally. Scores measure statistical
deviation from that population. They are not fault diagnoses.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .config import AnomalyConfig, Config
from .features import FeatureSpec
from .io import read_json, write_json
from .schema import CYCLE, ID
from .targets import split_engines


def quantile_key(q: float) -> str:
    return f"{q:g}"


def persistent(flags: np.ndarray, window: int, minimum: int) -> np.ndarray:
    """True where at least ``minimum`` of the trailing ``window`` observations are flagged."""
    counts = pd.Series(np.asarray(flags, float)).rolling(window, min_periods=1).sum()
    return (counts >= minimum).to_numpy()


class AnomalyModel:
    sensors: list[str]
    thresholds: dict[str, float]

    def smooth(self, df: pd.DataFrame) -> np.ndarray:
        """Trailing mean of each sensor, computed separately for each engine."""
        parts = [
            g[self.sensors].rolling(self.window, min_periods=1).mean().to_numpy()
            for _, g in df.groupby(ID, sort=False)
        ]
        return np.vstack(parts)

    def fit(self, train: pd.DataFrame, cfg: Config) -> None:
        a = cfg.anomaly
        spec = FeatureSpec.fit(train, cfg.features, cfg.data.near_constant_share)
        self.sensors, self.window = spec.sensors, a.smoothing_window
        reference = train[train[CYCLE] <= a.reference_cycles]
        fit_ids, cal_ids = split_engines(train[ID], a.calibration_share, cfg.seed)
        fit_x = self.smooth(reference[reference[ID].isin(fit_ids)])
        self.center, self.spread = fit_x.mean(axis=0), fit_x.std(axis=0)
        self.forest = IsolationForest(
            n_estimators=a.n_estimators, random_state=cfg.seed, n_jobs=1
        ).fit(fit_x)
        # Thresholds come from engines the forest has not seen, so quantiles are honest.
        cal = self.score(reference[reference[ID].isin(cal_ids)])
        self.thresholds = {quantile_key(q): float(np.quantile(cal, q)) for q in a.quantiles}
        self.info = {
            "reference_cycles": a.reference_cycles,
            "smoothing_window": a.smoothing_window,
            "fit_engines": len(fit_ids),
            "calibration_engines": len(cal_ids),
            "reference_rows": len(fit_x),
            "calibration_rows": len(cal),
            "sensors": self.sensors,
            "thresholds": self.thresholds,
            "default_quantile": quantile_key(a.default_quantile),
            "persistence_window": a.persistence_window,
            "persistence_min": a.persistence_min,
        }

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Isolation Forest anomaly score in (0, 1); higher is more unusual."""
        return -self.forest.score_samples(self.smooth(df))

    def deviations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Smoothed sensors in reference standard deviations."""
        z = (self.smooth(df) - self.center) / self.spread
        return pd.DataFrame(z, columns=self.sensors, index=df.index)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.forest, directory / "model.joblib", compress=3)
        write_json(
            directory / "anomaly.json",
            {**self.info, "center": self.center, "spread": self.spread},
        )

    @classmethod
    def load(cls, directory: Path) -> AnomalyModel:
        model = cls()
        meta = read_json(directory / "anomaly.json")
        model.center = np.array(meta.pop("center"))
        model.spread = np.array(meta.pop("spread"))
        model.info = meta
        model.sensors, model.window = meta["sensors"], meta["smoothing_window"]
        model.thresholds = meta["thresholds"]
        model.forest = joblib.load(directory / "model.joblib")
        return model


def life_stage_summary(model: AnomalyModel, train: pd.DataFrame, cfg: AnomalyConfig) -> list[dict]:
    """Share of training cycles above the default threshold by remaining life.

    Descriptive only: no independent anomaly labels exist, so no accuracy is claimed.
    """
    rul = (train.groupby(ID)[CYCLE].transform("max") - train[CYCLE]).to_numpy()
    score = model.score(train)
    flagged = score > model.thresholds[quantile_key(cfg.default_quantile)]
    edges = [(0, 10), (11, 25), (26, 50), (51, 75), (76, 100), (101, 150), (151, 10_000)]
    rows = []
    for lo, hi in edges:
        mask = (rul >= lo) & (rul <= hi)
        if mask.any():
            rows.append(
                {
                    "rul_from": lo,
                    "rul_to": hi if hi < 10_000 else None,
                    "cycles": int(mask.sum()),
                    "flagged_share": float(flagged[mask].mean()),
                    "median_score": float(np.median(score[mask])),
                }
            )
    return rows
