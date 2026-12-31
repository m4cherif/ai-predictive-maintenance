"""Typed configuration loaded from YAML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paths(_Strict):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts/fd001")
    reports_dir: Path = Path("reports")


class DataConfig(_Strict):
    subset: Literal["FD001"] = "FD001"
    source: Literal["nasa", "synthetic"] = "nasa"
    near_constant_share: float = Field(0.95, gt=0.5, le=1.0)


class TargetConfig(_Strict):
    rul_cap: int | None = Field(125, gt=0)
    train_uncapped_ablation: bool = True


class SplitConfig(_Strict):
    cv_folds: int = Field(5, ge=2)
    early_stopping_share: float = Field(0.15, gt=0, lt=0.5)
    endpoints_per_engine: int = Field(10, ge=1)
    min_observed_cycles: int = Field(30, ge=1)


class FeatureConfig(_Strict):
    window: int = Field(20, ge=2)
    baseline_cycles: int = Field(10, ge=1)


class RidgeConfig(_Strict):
    alpha: float = 10.0


class ForestConfig(_Strict):
    n_estimators: int = 200
    max_depth: int | None = 14
    min_samples_leaf: int = 5
    max_features: float = 0.33


class XGBConfig(_Strict):
    n_estimators: int = 800
    learning_rate: float = 0.04
    max_depth: int = 5
    min_child_weight: float = 10
    subsample: float = 0.8
    colsample_bytree: float = 0.5
    reg_lambda: float = 2.0
    early_stopping_rounds: int = 40


class LSTMConfig(_Strict):
    sequence_length: int = Field(30, ge=2)
    hidden_size: int = 48
    dropout: float = 0.2
    learning_rate: float = 2e-3
    batch_size: int = 256
    max_epochs: int = 40
    patience: int = 6


class ModelsConfig(_Strict):
    ridge: RidgeConfig = RidgeConfig()
    random_forest: ForestConfig = ForestConfig()
    xgboost: XGBConfig = XGBConfig()
    lstm: LSTMConfig = LSTMConfig()


class AnomalyConfig(_Strict):
    reference_cycles: int = 30
    smoothing_window: int = 5
    calibration_share: float = Field(0.2, gt=0, lt=0.5)
    n_estimators: int = 200
    quantiles: list[float] = [0.9, 0.95, 0.975, 0.99, 0.995]
    default_quantile: float = 0.99
    persistence_window: int = 5
    persistence_min: int = 3

    @model_validator(mode="after")
    def _check(self) -> AnomalyConfig:
        if self.default_quantile not in self.quantiles:
            raise ValueError("default_quantile must be one of quantiles")
        if self.persistence_min > self.persistence_window:
            raise ValueError("persistence_min cannot exceed persistence_window")
        return self


class ExplainConfig(_Strict):
    background_rows: int = 2000


class MaintenanceConfig(_Strict):
    """Illustrative planning assumptions. Not derived from any aviation standard."""

    critical_rul: float = Field(20, ge=0, le=500)
    high_rul: float = Field(50, ge=0, le=500)
    medium_rul: float = Field(90, ge=0, le=500)
    escalate_on_anomaly: bool = True
    capacity_per_period: int = Field(10, ge=1, le=100)
    period_cycles: int = Field(10, ge=1, le=200)
    safety_margin_cycles: float = Field(5, ge=0, le=100)
    hours_critical: float = Field(16, ge=0, le=1000)
    hours_high: float = Field(10, ge=0, le=1000)
    hours_medium: float = Field(6, ge=0, le=1000)

    @model_validator(mode="after")
    def _ordered(self) -> MaintenanceConfig:
        if not self.critical_rul < self.high_rul < self.medium_rul:
            raise ValueError("risk thresholds must satisfy critical_rul < high_rul < medium_rul")
        return self


class Config(_Strict):
    name: str = "fd001"
    seed: int = 42
    threads: int = Field(4, ge=1)
    paths: Paths = Paths()
    data: DataConfig = DataConfig()
    target: TargetConfig = TargetConfig()
    split: SplitConfig = SplitConfig()
    features: FeatureConfig = FeatureConfig()
    models: ModelsConfig = ModelsConfig()
    anomaly: AnomalyConfig = AnomalyConfig()
    explain: ExplainConfig = ExplainConfig()
    maintenance: MaintenanceConfig = MaintenanceConfig()

    def resolve_paths(self, root: Path) -> Config:
        """Return a copy whose relative paths are anchored at ``root``."""
        fields = {k: (root / v).resolve() for k, v in self.paths.model_dump().items()}
        return self.model_copy(update={"paths": Paths(**fields)})


def load_config(path: str | Path | None = None, root: Path = PROJECT_ROOT) -> Config:
    path = Path(path) if path else PROJECT_ROOT / "configs" / "fd001.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Config(**raw).resolve_paths(root)


def limit_threads(n: int) -> None:
    """Cap native thread pools. Call before heavy numerical work."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(n)
    import torch

    torch.set_num_threads(n)
