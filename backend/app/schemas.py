"""Request and response models. These drive validation and the OpenAPI document."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from turbofan_pdm.config import MaintenanceConfig

Band = Literal["critical", "high", "medium", "low"]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: list[dict] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    ready: bool
    artifact_version: str | None = None
    selected_model: str | None = None
    data_source: str | None = None
    detail: str | None = None


class SensorInfo(BaseModel):
    id: str
    symbol: str
    description: str
    unit: str


class ModelRef(BaseModel):
    id: str
    label: str
    rul_cap: float | None


class Meta(BaseModel):
    data_source: Literal["nasa", "synthetic"]
    artifact_version: str
    created_utc: str
    package_version: str
    config_hash: str
    selected_model: str
    models: list[ModelRef]
    explained_model: str
    sensors: list[SensorInfo]
    anomaly: dict
    maintenance_defaults: MaintenanceConfig


class EngineRow(BaseModel):
    engine_id: int
    observed_cycles: int
    predicted_rul: float
    rul_low: float
    rul_high: float
    anomaly_score: float
    anomaly_persistent: bool
    risk_band: Band
    escalated: bool


class EngineList(BaseModel):
    model: str
    engines: list[EngineRow]


class EngineDetail(EngineRow):
    model: str


class HistogramBin(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    from_: float = Field(alias="from")
    to: float
    engines: int


class FleetSummary(BaseModel):
    model: str
    engines: int
    median_predicted_rul: float
    band_counts: dict[Band, int]
    persistent_anomalies: int
    rul_histogram: list[HistogramBin]


class ReferenceStat(BaseModel):
    mean: float
    std: float


class SensorHistory(BaseModel):
    engine_id: int
    cycles: list[int]
    sensors: dict[str, list[float]]
    settings: dict[str, list[float]]
    reference: dict[str, ReferenceStat]


class ModelPrediction(BaseModel):
    history: list[float]
    current: float
    low: float
    high: float


class PredictionHistory(BaseModel):
    engine_id: int
    cycles: list[int]
    models: dict[str, ModelPrediction]


class Contribution(BaseModel):
    feature: str
    source: str
    statistic: str
    value: float
    contribution: float


class SourceContribution(BaseModel):
    source: str
    contribution: float


class Explanation(BaseModel):
    engine_id: int
    cycle: int
    model: str
    method: str
    baseline: float
    prediction: float
    contributions: list[Contribution]
    other_contribution: float
    by_source: list[SourceContribution]


class AnomalyHistory(BaseModel):
    engine_id: int
    cycles: list[int]
    scores: list[float]
    thresholds: dict[str, float]
    default_quantile: str
    deviations: dict[str, list[float]]


class QuantileFlags(BaseModel):
    flagged: int
    persistent: bool


class AnomalyRow(BaseModel):
    engine_id: int
    observed_cycles: int
    latest_score: float
    max_score: float
    top_sensor: str
    top_deviation: float
    by_quantile: dict[str, QuantileFlags]


class AnomalyRanking(BaseModel):
    thresholds: dict[str, float]
    default_quantile: str
    engines: list[AnomalyRow]
    life_stages: list[dict]


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str | None = Field(None, max_length=40)
    rules: MaintenanceConfig = MaintenanceConfig()


class PlanItem(BaseModel):
    rank: int
    engine_id: int
    risk_band: Band
    predicted_rul: float
    anomaly_persistent: bool
    escalated: bool
    period: int
    due_cycle: int
    hours: float
    at_risk: bool


class PlanPeriod(BaseModel):
    period: int
    engines: int
    hours: float
    at_risk: int


class PlanSummary(BaseModel):
    band_counts: dict[Band, int]
    queued: int
    periods: int
    total_hours: float
    at_risk: int


class Plan(BaseModel):
    model: str
    assumptions: MaintenanceConfig
    summary: PlanSummary
    items: list[PlanItem]
    periods: list[PlanPeriod]


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=60)
    rules: MaintenanceConfig


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str | None = Field(None, max_length=40)
    scenarios: list[Scenario] = Field(min_length=1, max_length=6)


class ScenarioResult(BaseModel):
    name: str
    summary: PlanSummary


class ScenarioResponse(BaseModel):
    model: str
    scenarios: list[ScenarioResult]


class CycleReading(BaseModel):
    """One operational cycle: three settings and all 21 sensors, in dataset order."""

    model_config = ConfigDict(extra="forbid")
    cycle: int = Field(ge=1, le=2000)
    settings: list[FiniteFloat] = Field(min_length=3, max_length=3)
    sensors: list[FiniteFloat] = Field(min_length=21, max_length=21)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str | None = Field(None, max_length=40)
    history: list[CycleReading] = Field(min_length=1, max_length=2000)


class PredictResponse(BaseModel):
    model: str
    cycle: int
    predicted_rul: float
    rul_low: float
    rul_high: float
    anomaly_score: float
    anomaly_persistent: bool
