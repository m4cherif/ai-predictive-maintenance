# Methodology

## Target

For a training engine, RUL is its last cycle minus the current cycle. The primary models train on
`min(RUL, 125)`. Early in life the sensors barely change, so they cannot separate 250 cycles left
from 200. The cap of 125 is a common choice for this dataset and was not tuned here.

**The cap affects training only. Every reported metric uses uncapped RUL.**

## Features

All features at cycle *t* use rows up to *t* of the same engine.

| Feature | Definition | Why |
|---|---|---|
| Cycle, settings 1 and 2 | Current value | Age and operating point |
| Sensor | Current value | Latest state |
| Mean, SD, min, max | Last 20 cycles | Reduces noise, captures spread |
| Delta | Change since the previous cycle | Sudden shifts |
| Slope | Least-squares trend, last 20 cycles | Speed of degradation |
| Drift | Rolling mean minus the engine's mean over its first 10 cycles | Removes differences between engines |

With 14 sensors this gives 115 features. The LSTM reads the raw cycle, settings and sensors over
30 cycles. Shorter histories are padded by repeating the first reading.

## Splits

1. Five folds over the 100 training engines. Engines are assigned, never rows.
2. In each fold, XGBoost and the LSTM hold out 15% of the fitting engines for early stopping. The
   scored fold plays no part in that.
3. Each held-out engine is scored at 10 random cut-off cycles between cycle 30 and failure. All
   models share the same 1,000 endpoints.

Column selection and scaling are learned from the fitting engines in each fold.

## Selection

The rule is fixed in code: lowest cross-validation RMSE among the capped models. It is written to
`selection.json`, and the test step refuses to run without that file.

## Results

<!-- results:start -->
| Model | CV RMSE | Test RMSE (95% CI) | Test MAE | Test R² | NASA score (sum) | Train time | Latency (median) | Size |
|---|---|---|---|---|---|---|---|---|
| Median baseline | 59.65 | 49.82 (43.7–55.5) | 39.08 | -0.437 | 166,571 | 0.0 s | 0.0 ms | 21 B |
| Ridge regression | 36.72 | 17.63 (15.4–19.8) | 14.31 | 0.820 | 472 | 0.3 s | 2.6 ms | 4.1 kB |
| Random forest | 32.87 | 14.09 (11.8–16.3) | 10.53 | 0.885 | 274 | 28.7 s | 9.1 ms | 10.1 MB |
| **XGBoost (selected)** | 32.49 | 12.92 (11.0–14.8) | 9.69 | 0.903 | 238 | 3.4 s | 3.6 ms | 1.4 MB |
| LSTM | 35.19 | 18.87 (15.6–22.1) | 13.50 | 0.794 | 609 | 17.4 s | 5.8 ms | 60.6 kB |
<!-- results:end -->

### Why validation RMSE is higher than test RMSE

XGBoost scores 32.5 on validation and 12.9 on test. The two sets ask different questions.

<!-- gap:start -->
| XGBoost | Validation | Test |
|---|---|---|
| Endpoints | 1,000 | 100 |
| Longest actual RUL | 331 | 145 |
| Share with RUL above 125 | 25% | 11% |
| RMSE, all endpoints | 32.49 | 12.92 |
| RMSE, RUL up to 125 | 12.40 | 12.25 |
| RMSE, RUL above 125 | 61.56 | 17.46 |
| Share of squared error from RUL above 125 | 89% | 20% |
| RMSE of a perfect model that never exceeds 125 | 27.97 | 3.74 |
<!-- gap:end -->

- **The endpoints differ.** Validation cuts each engine at random points over its whole life, so a
  quarter of its endpoints have more than 125 cycles left, up to 331. The test set has 11% above
  125, and none above 145.
- **The cap makes those endpoints unreachable.** A model trained on targets capped at 125 predicts
  about 125 for a healthy engine, even with 300 cycles left. Such endpoints cause 89% of the
  squared validation error. Even a perfect model that never exceeds 125 would score 28.0 on
  validation, but only 3.7 on test.
- **Where the cap does not matter, the results agree.** With 125 cycles or fewer left, RMSE is 12.4
  on validation and 12.3 on test.

The gap therefore comes from what is being scored, not from a fault in validation. Validation RMSE is suitable for ranking the capped models, which share the same endpoints
and the same cap. It is not a forecast of test RMSE. Test RMSE in turn describes engines with 145
cycles or fewer left, and would be higher for a fleet with many new engines.

### Late predictions

A late prediction says an engine has more life left than it does, which is the unsafe direction.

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

XGBoost is late for 55 of 100 test engines. Near failure the errors are smaller but lean late: 24
of the 33 engines with 50 cycles or fewer left are overestimated, by up to 14.5 cycles. The largest
errors, 33 and 35 cycles, come from engines with fewer than 75 observed cycles. The models minimise
squared error, which treats early and late errors alike, and no safety offset is applied.

### Uncertainty

Intervals use 5,000 paired bootstrap resamples of the test engines. They reflect which engines
were sampled, not variation from retraining. Over five seeds the independent audit varies by about
0.5 cycles.

<!-- detail:start -->
| Model | CV RMSE, RUL ≤ cap | CV fold RMSE range | RMSE difference to selected (95% CI) | Bias | Late share | 80% band coverage |
|---|---|---|---|---|---|---|
| Median baseline | 53.77 | 51.1–69.4 | +29.8 to +43.7 | +27.5 | 67% | 88% |
| Ridge regression | 19.20 | 26.1–52.3 | +2.5 to +7.0 | +0.7 | 53% | 82% |
| Random forest | 13.36 | 20.3–48.5 | +0.1 to +2.3 | -1.7 | 52% | 86% |
| XGBoost | 12.40 | 19.4–47.7 | – | -0.1 | 55% | 86% |
| LSTM | 14.95 | 22.7–51.6 | +3.2 to +8.5 | -3.7 | 54% | 87% |
<!-- detail:end -->

### Capped or uncapped training

<!-- ablation:start -->
| Model | CV RMSE capped | CV RMSE uncapped | Test RMSE capped | Test RMSE uncapped | Test NASA capped | Test NASA uncapped |
|---|---|---|---|---|---|---|
| Median baseline | 59.65 | 59.65 | 49.82 | 49.82 | 166,571 | 166,571 |
| Ridge regression | 36.72 | 40.47 | 17.63 | 29.66 | 472 | 5,721 |
| Random forest | 32.87 | 29.64 | 14.09 | 24.89 | 274 | 283,238 |
| XGBoost | 32.49 | 31.60 | 12.92 | 25.03 | 238 | 30,903 |
| LSTM | 35.19 | 34.98 | 18.87 | 28.33 | 609 | 6,289 |
<!-- ablation:end -->

**Uncapped training has the lower cross-validation RMSE for random forest, XGBoost and the LSTM.**
The uncapped random forest has the lowest of all. That metric includes many early-life endpoints
that a capped model cannot reach. On validation endpoints with 125 cycles or fewer left, capped
XGBoost has an RMSE of 12.4 and uncapped XGBoost 23.8. Capping was chosen by design before
training, because planning depends on accuracy near failure. The uncapped variants were never
candidates for selection. If you need estimates over the whole life, choose differently.

## Metrics

With *d* = predicted − actual, the NASA score is the sum over engines of `exp(−d/13) − 1` when
*d* < 0 and `exp(d/10) − 1` otherwise. Being 10 cycles late costs as much as being 13 early.
MAE, RMSE and R² are standard.

Latency is the median of 40 runs for one engine with a typical history, including feature
preparation. It excludes HTTP. Timings come from an Intel Core i7-1355U limited to four threads.

## Likely ranges

Validation errors are grouped by predicted RUL. The 10th and 90th percentiles in each group are
added to a new prediction. This is a heuristic with no formal guarantee. Test coverage is in the
uncertainty table above, against a target of 80%.

## Anomaly detection

An Isolation Forest is fitted on five-cycle sensor averages from the first 30 cycles of 80 training
engines. Thresholds are percentiles of its scores on the same early cycles of the other 20 engines.
An anomaly is persistent when at least 3 of the last 5 cycles exceed the threshold. An engine's
first cycles are noisier, because fewer readings are averaged.

There are no anomaly labels, so no accuracy is claimed. As a description, about 1% of training
cycles with more than 150 cycles left are flagged, and all cycles with 25 or fewer left.

## Leakage checks

| Risk | Check |
|---|---|
| Future data in features | Prefix and full history give equal features. Corrupting later rows changes nothing earlier |
| Same for models | Each model gives equal predictions on a prefix and on the full history |
| Shared engines | Folds are disjoint and cover each engine once |
| Preprocessing | Corrupting early-stopping engines does not change the scaler |
| Test data in selection | Test loaders are disabled while CV, selection and training run |
| Engine number | Relabelling an engine does not change its prediction |
| Implementation error | A separate script reproduces the result |

The test step was run more than once during development, to refresh timings and reports. No model
setting, feature or selection rule changed after the first test result.
