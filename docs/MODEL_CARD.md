# Model card

## Model

| | |
|---|---|
| Selected model | XGBoost regressor, 115 causal features |
| Output | Remaining useful life in cycles, never below 0 |
| Training data | NASA C-MAPSS FD001, 100 simulated run-to-failure engines |
| Training target | RUL capped at 125 cycles |
| Author | Mohamed Cherif |

The API also serves the median, ridge, random forest and LSTM models for comparison.

## Intended use

Learning, research and demonstration of prognostics methods on simulated data.

**Not for** real engines, airworthiness decisions or maintenance scheduling. The models have never
seen data from a real engine.

## Performance

Official FD001 test set, last observed cycle of 100 engines, uncapped ground truth.

<!-- results:start -->
| Model | CV RMSE | Test RMSE (95% CI) | Test MAE | Test R² | NASA score (sum) | Train time | Latency (median) | Size |
|---|---|---|---|---|---|---|---|---|
| Median baseline | 59.65 | 49.82 (43.7–55.5) | 39.08 | -0.437 | 166,571 | 0.0 s | 0.0 ms | 21 B |
| Ridge regression | 36.72 | 17.63 (15.4–19.8) | 14.31 | 0.820 | 472 | 0.3 s | 2.6 ms | 4.1 kB |
| Random forest | 32.87 | 14.09 (11.8–16.3) | 10.53 | 0.885 | 274 | 28.7 s | 9.1 ms | 10.1 MB |
| **XGBoost (selected)** | 32.49 | 12.92 (11.0–14.8) | 9.69 | 0.903 | 238 | 3.4 s | 3.6 ms | 1.4 MB |
| LSTM | 35.19 | 18.87 (15.6–22.1) | 13.50 | 0.794 | 609 | 17.4 s | 5.8 ms | 60.6 kB |
<!-- results:end -->

<!-- detail:start -->
| Model | CV RMSE, RUL ≤ cap | CV fold RMSE range | RMSE difference to selected (95% CI) | Bias | Late share | 80% band coverage |
|---|---|---|---|---|---|---|
| Median baseline | 53.77 | 51.1–69.4 | +29.8 to +43.7 | +27.5 | 67% | 88% |
| Ridge regression | 19.20 | 26.1–52.3 | +2.5 to +7.0 | +0.7 | 53% | 82% |
| Random forest | 13.36 | 20.3–48.5 | +0.1 to +2.3 | -1.7 | 52% | 86% |
| XGBoost | 12.40 | 19.4–47.7 | – | -0.1 | 55% | 86% |
| LSTM | 14.95 | 22.7–51.6 | +3.2 to +8.5 | -3.7 | 54% | 87% |
<!-- detail:end -->

For XGBoost, RMSE by actual RUL:

| Actual RUL | 0–25 | 26–50 | 51–75 | 76–100 | 101+ |
|---|---|---|---|---|---|
| RMSE | 4.4 | 5.2 | 10.0 | 17.0 | 15.6 |

## Known weaknesses

- **Late predictions.** The model overestimates remaining life for 55 of 100 test engines,
  including 24 of the 33 with 50 cycles or fewer left. Near failure it is late by up to 14.5
  cycles. The two largest errors are 33 and 35 cycles late, for engines observed for fewer than 75
  cycles. No safety offset is applied, so never read a prediction as a safe limit.

<!-- late:start -->
| Actual RUL | Engines | Predicted late | Late by more than 10 | Largest late error |
|---|---|---|---|---|
| 0–25 | 19 | 14 | 1 | 12.2 cycles |
| 26–50 | 14 | 10 | 1 | 14.5 cycles |
| 51–75 | 10 | 4 | 3 | 14.8 cycles |
| 76–100 | 24 | 17 | 11 | 34.7 cycles |
| 101+ | 33 | 10 | 6 | 15.9 cycles |
| All | 100 | 55 | 22 | 34.7 cycles |
<!-- late:end -->

- **Saturation.** Predictions level off near 125, so longer lives are underestimated.
- **Narrow scope.** One operating condition and one fault mode. Expect failure on FD002 to FD004
  without retraining.
- **Likely ranges** are empirical and have no formal guarantee.

## Explanations

SHAP values describe the XGBoost model only. They show how inputs moved the estimate from its
baseline. Correlated sensors share credit, and a high value does not identify a failing part.

## Anomaly model

Isolation Forest fitted on early-life cycles. It reports statistical deviation and has not been
validated as a fault detector.

## Planning rules

Risk bands, hours and capacity are illustrative. The planner receives predictions and anomaly
flags only, never ground truth.
