"""Common model interface, plus the scikit-learn and XGBoost implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import Config
from ..features import FeatureSpec, build_features
from ..io import read_json, write_json
from ..schema import ID
from ..targets import compute_rul, split_engines


class RULModel(ABC):
    """A model that maps engine histories to one RUL estimate per observed cycle.

    ``fit`` receives only training engines and learns every preprocessing step from them.
    ``predict`` is causal: row t of an engine uses rows <= t of that engine.
    """

    kind: ClassVar[str]

    def __init__(self) -> None:
        self.info: dict[str, Any] = {}

    @abstractmethod
    def fit(self, train: pd.DataFrame, cfg: Config, cap: float | None, seed: int) -> None: ...

    @abstractmethod
    def _predict(self, df: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def save(self, directory: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> RULModel: ...

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Non-negative RUL estimates aligned with the rows of ``df``."""
        return np.maximum(np.asarray(self._predict(df), dtype=float), 0.0)


class MedianModel(RULModel):
    kind = "median"

    def fit(self, train, cfg, cap, seed):
        self.value = float(compute_rul(train, cap).median())
        self.info = {"constant_prediction": self.value}

    def _predict(self, df):
        return np.full(len(df), self.value)

    def save(self, directory):
        write_json(directory / "model.json", {"value": self.value})

    @classmethod
    def load(cls, directory):
        model = cls()
        model.value = float(read_json(directory / "model.json")["value"])
        return model


class _TabularModel(RULModel):
    spec: FeatureSpec

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        return build_features(df, self.spec).to_numpy(np.float32)

    def _fit_spec(self, train: pd.DataFrame, cfg: Config) -> None:
        self.spec = FeatureSpec.fit(train, cfg.features, cfg.data.near_constant_share)

    def _save_spec(self, directory: Path) -> None:
        write_json(directory / "features.json", self.spec.to_dict())

    def _load_spec(self, directory: Path) -> None:
        self.spec = FeatureSpec(**read_json(directory / "features.json"))


class _SklearnModel(_TabularModel):
    """Persisted with joblib. Only loaded after a manifest hash check (see artifacts.py)."""

    def _estimator(self, cfg: Config, seed: int) -> Any:
        raise NotImplementedError

    def fit(self, train, cfg, cap, seed):
        self._fit_spec(train, cfg)
        self.estimator = self._estimator(cfg, seed)
        self.estimator.fit(self._matrix(train), compute_rul(train, cap))
        self.info = {"n_features": len(self.spec.names)}

    def _predict(self, df):
        return self.estimator.predict(self._matrix(df))

    def save(self, directory):
        self._save_spec(directory)
        joblib.dump(self.estimator, directory / "model.joblib", compress=3)

    @classmethod
    def load(cls, directory):
        model = cls()
        model._load_spec(directory)
        model.estimator = joblib.load(directory / "model.joblib")
        return model


class RidgeModel(_SklearnModel):
    kind = "ridge"

    def _estimator(self, cfg, seed):
        return make_pipeline(StandardScaler(), Ridge(alpha=cfg.models.ridge.alpha))


class ForestModel(_SklearnModel):
    kind = "random_forest"

    def _estimator(self, cfg, seed):
        return RandomForestRegressor(
            **cfg.models.random_forest.model_dump(), n_jobs=cfg.threads, random_state=seed
        )

    @classmethod
    def load(cls, directory):
        model = super().load(directory)
        model.estimator.n_jobs = 1  # thread start-up dominates for small inference batches
        return model


class XGBModel(_TabularModel):
    kind = "xgboost"

    def fit(self, train, cfg, cap, seed):
        fit_ids, stop_ids = split_engines(train[ID], cfg.split.early_stopping_share, seed)
        fit_df, stop_df = train[train[ID].isin(fit_ids)], train[train[ID].isin(stop_ids)]
        self._fit_spec(fit_df, cfg)
        params = cfg.models.xgboost.model_dump()
        reg = xgb.XGBRegressor(
            **params,
            tree_method="hist",
            objective="reg:squarederror",
            n_jobs=cfg.threads,
            random_state=seed,
        )
        reg.fit(
            self._matrix(fit_df),
            compute_rul(fit_df, cap),
            eval_set=[(self._matrix(stop_df), compute_rul(stop_df, cap))],
            verbose=False,
        )
        best = int(reg.best_iteration) + 1
        self.booster = reg.get_booster()[:best]
        self.info = {
            "n_features": len(self.spec.names),
            "trees": best,
            "early_stopping_engines": len(stop_ids),
        }

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        return self._matrix(df)

    def _predict(self, df):
        return self.booster.inplace_predict(self._matrix(df))

    def save(self, directory):
        self._save_spec(directory)
        self.booster.save_model(directory / "model.ubj")

    @classmethod
    def load(cls, directory):
        model = cls()
        model._load_spec(directory)
        model.booster = xgb.Booster()
        model.booster.load_model(directory / "model.ubj")
        model.booster.set_param({"nthread": 1})
        return model


def _types() -> dict[str, type[RULModel]]:
    from .lstm import LSTMModel

    return {m.kind: m for m in (MedianModel, RidgeModel, ForestModel, XGBModel, LSTMModel)}


MODEL_TYPES = ("median", "ridge", "random_forest", "xgboost", "lstm")
MODEL_LABELS = {
    "median": "Median baseline",
    "ridge": "Ridge regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
}


def create_model(kind: str) -> RULModel:
    return _types()[kind]()


def load_model(kind: str, directory: Path) -> RULModel:
    return _types()[kind].load(directory)
