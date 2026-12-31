export type Band = 'critical' | 'high' | 'medium' | 'low'

export interface SensorInfo {
  id: string
  symbol: string
  description: string
  unit: string
}

export interface Rules {
  critical_rul: number
  high_rul: number
  medium_rul: number
  escalate_on_anomaly: boolean
  capacity_per_period: number
  period_cycles: number
  safety_margin_cycles: number
  hours_critical: number
  hours_high: number
  hours_medium: number
}

export interface Meta {
  data_source: 'nasa' | 'synthetic'
  artifact_version: string
  created_utc: string
  package_version: string
  config_hash: string
  selected_model: string
  models: { id: string; label: string; rul_cap: number | null }[]
  explained_model: string
  sensors: SensorInfo[]
  anomaly: {
    reference_cycles: number
    smoothing_window: number
    fit_engines: number
    calibration_engines: number
    default_quantile: string
    thresholds: Record<string, number>
    persistence_window: number
    persistence_min: number
    sensors: string[]
  }
  maintenance_defaults: Rules
}

export interface EngineRow {
  engine_id: number
  observed_cycles: number
  predicted_rul: number
  rul_low: number
  rul_high: number
  anomaly_score: number
  anomaly_persistent: boolean
  risk_band: Band
  escalated: boolean
}

export interface EngineList {
  model: string
  engines: EngineRow[]
}

export interface HistogramBin {
  from: number
  to: number
  engines: number
}

export interface FleetSummary {
  model: string
  engines: number
  median_predicted_rul: number
  band_counts: Record<Band, number>
  persistent_anomalies: number
  rul_histogram: HistogramBin[]
}

export interface SensorHistory {
  engine_id: number
  cycles: number[]
  sensors: Record<string, number[]>
  settings: Record<string, number[]>
  reference: Record<string, { mean: number; std: number }>
}

export interface PredictionHistory {
  engine_id: number
  cycles: number[]
  models: Record<string, { history: number[]; current: number; low: number; high: number }>
}

export interface Explanation {
  engine_id: number
  cycle: number
  model: string
  method: string
  baseline: number
  prediction: number
  contributions: {
    feature: string
    source: string
    statistic: string
    value: number
    contribution: number
  }[]
  other_contribution: number
  by_source: { source: string; contribution: number }[]
}

export interface GlobalExplanation {
  model: string
  method: string
  baseline: number
  sample_rows: number
  features: { feature: string; source: string; statistic: string; importance: number }[]
  sources: { source: string; importance: number }[]
}

export interface AnomalyHistory {
  engine_id: number
  cycles: number[]
  scores: number[]
  thresholds: Record<string, number>
  default_quantile: string
  deviations: Record<string, number[]>
}

export interface AnomalyRanking {
  thresholds: Record<string, number>
  default_quantile: string
  engines: {
    engine_id: number
    observed_cycles: number
    latest_score: number
    max_score: number
    top_sensor: string
    top_deviation: number
    by_quantile: Record<string, { flagged: number; persistent: boolean }>
  }[]
  life_stages: {
    rul_from: number
    rul_to: number | null
    cycles: number
    flagged_share: number
    median_score: number
  }[]
}

export interface PlanItem {
  rank: number
  engine_id: number
  risk_band: Band
  predicted_rul: number
  anomaly_persistent: boolean
  escalated: boolean
  period: number
  due_cycle: number
  hours: number
  at_risk: boolean
}

export interface PlanSummary {
  band_counts: Record<Band, number>
  queued: number
  periods: number
  total_hours: number
  at_risk: number
}

export interface Plan {
  assumptions: Rules
  summary: PlanSummary
  items: PlanItem[]
  periods: { period: number; engines: number; hours: number; at_risk: number }[]
}

export interface Metrics {
  n: number
  mae: number
  rmse: number
  r2: number
  nasa_score: number
  nasa_score_mean: number
  bias: number
  late_share: number
}

export interface ModelResult {
  id: string
  kind: string
  label: string
  primary: boolean
  rul_cap: number | null
  cv: Metrics
  cv_within_cap: Metrics
  cv_fold_rmse: number[]
  test: Metrics
  test_bootstrap: { rmse_low: number; rmse_high: number; diff_low: number; diff_high: number }
  band_coverage: number
  latency_ms: { median: number; p95: number; history_cycles: number }
  size_bytes: number
  training: { seconds: number; peak_rss_mb: number; mean_cores: number }
  info: Record<string, unknown>
}

export interface Performance {
  selected: string
  selection: { rule: string; ranking: { id: string; cv_rmse: number }[]; test_set_used: boolean }
  cv: { folds: number; engines: number; endpoints: number }
  test_protocol: string
  models: ModelResult[]
  engine_ids: number[]
  observed_cycles: number[]
  actual: number[]
  predicted: Record<string, number[]>
  lstm_loss: { epoch: number; train_rmse: number; validation_rmse: number }[]
  resources: { seconds: number; peak_rss_mb: number; mean_cores: number; cv_reused: boolean }
}

interface SplitStats {
  rows: number
  engines: number
  cycles_min: number
  cycles_median: number
  cycles_max: number
}

export interface DatasetInfo {
  train: SplitStats
  test: SplitStats
  constant: string[]
  near_constant: string[]
  sensor_ranges: Record<string, { min: number; max: number; std: number }>
  test_values_outside_train_range: Record<string, number>
  provenance: {
    source: string
    source_url: string | null
    landing_page: string | null
    retrieved_utc?: string
    archive_sha256?: string
    file_sha256?: Record<string, string>
    license_note: string
  }
  eda: {
    lifetime_histogram: HistogramBin[]
    spearman_with_rul: Record<string, number>
    selected_sensors: string[]
    selected_settings: string[]
    n_tabular_features: number
  }
  sensors: SensorInfo[]
  config: {
    seed: number
    target: { rul_cap: number | null }
    split: {
      cv_folds: number
      early_stopping_share: number
      endpoints_per_engine: number
      min_observed_cycles: number
    }
    features: { window: number; baseline_cycles: number }
    models: {
      ridge: { alpha: number }
      random_forest: { n_estimators: number; max_depth: number | null; min_samples_leaf: number }
      xgboost: { n_estimators: number; learning_rate: number; max_depth: number }
      lstm: { sequence_length: number; hidden_size: number; max_epochs: number; patience: number }
    }
  }
  environment: Record<string, string>
}
