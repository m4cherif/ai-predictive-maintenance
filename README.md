# Aircraft Engine Predictive Maintenance

Predicts how many operating cycles a simulated turbofan engine has left, flags unusual sensor
behaviour, explains each prediction, and turns the results into an inspection queue. It covers the
full path from NASA's raw C-MAPSS files to a tested API and dashboard, and trains on a laptop CPU
in under ten minutes.

![Fleet overview](docs/screenshots/fleet-overview.png)

> Research and educational project on **simulated** data. It is not certified aviation maintenance
> software and must not be used for real maintenance decisions.

## Results

XGBoost was selected by cross-validation on training engines, before the test set was scored.
Its error on the 100 official FD001 test engines is **12.9 cycles RMSE**, against uncapped
ground truth.

<!-- results:start -->
| Model | CV RMSE | Test RMSE (95% CI) | Test MAE | Test R² | NASA score (sum) | Train time | Latency (median) | Size |
|---|---|---|---|---|---|---|---|---|
| Median baseline | 59.65 | 49.82 (43.7–55.5) | 39.08 | -0.437 | 166,571 | 0.0 s | 0.0 ms | 21 B |
| Ridge regression | 36.72 | 17.63 (15.4–19.8) | 14.31 | 0.820 | 472 | 0.3 s | 2.6 ms | 4.1 kB |
| Random forest | 32.87 | 14.09 (11.8–16.3) | 10.53 | 0.885 | 274 | 28.7 s | 9.1 ms | 10.1 MB |
| **XGBoost (selected)** | 32.49 | 12.92 (11.0–14.8) | 9.69 | 0.903 | 238 | 3.4 s | 3.6 ms | 1.4 MB |
| LSTM | 35.19 | 18.87 (15.6–22.1) | 13.50 | 0.794 | 609 | 17.4 s | 5.8 ms | 60.6 kB |
<!-- results:end -->

- Lower is better except for R². The NASA score penalises late predictions more than early ones.
- Accuracy is best close to failure: RMSE is 4.4 cycles for engines with 25 or fewer cycles left.
- Validation RMSE is higher because it includes engines with up to 331 cycles left, while models
  trained with a cap of 125 cannot predict much beyond 125. With 125 cycles or fewer left, XGBoost
  scores 12.4 on validation and 12.3 on test.
  [Full explanation](docs/METHODOLOGY.md#why-validation-rmse-is-higher-than-test-rmse).
- The simpler models are competitive. Random forest is about 1 cycle behind, and ridge regression
  beats the LSTM on test RMSE. No model had a hyperparameter search, so this does not show that
  LSTMs are worse in general.

12.9 is a strong score for a tabular model, so it was checked with a
[separate implementation](scripts/independent_audit.py) that shares no code with the package. It
gives 12.4 to 13.0 over five seeds. Without the rolling and drift features the same model scores
18.0, and shuffling the ground truth gives 57.9.

Full tables: [reports/evaluation.md](reports/evaluation.md). Intended use and limits:
[docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## The problem

Servicing an engine too early wastes usable life. Servicing it too late risks failure. Condition
data can help rank which engines need attention first. This project works through that question:
how much life is left, how sure is the model, which sensors drive the estimate, and what fits into
limited inspection capacity.

## Features

- **RUL prediction** with five models: median baseline, ridge, random forest, XGBoost and LSTM.
- **Likely ranges** taken from errors on held-out engines.
- **Explanations** with TreeSHAP, per prediction and overall, for the XGBoost model.
- **Anomaly detection** with an Isolation Forest fitted on early-life cycles.
- **Maintenance planning** with adjustable thresholds and capacity, scenario comparison and CSV
  export. All planning values are illustrative.
- **Dashboard** with seven pages, light and dark modes, and a table view for every chart.
- **Two modes**: live FastAPI inference, or a static demo built from precomputed output.

| | |
|---|---|
| ![RUL prediction](docs/screenshots/rul-prediction.png) | ![Anomaly detection](docs/screenshots/anomaly-detection.png) |
| ![Maintenance planning](docs/screenshots/maintenance-planning.png) | ![Model performance](docs/screenshots/model-performance.png) |

## Architecture

```mermaid
flowchart LR
    NASA[NASA C-MAPSS archive] -->|SHA-256 check| Prep[Validate and cache]
    Prep --> CV[Grouped cross-validation]
    CV --> Select[Select model]
    Select --> Train[Final training]
    Train --> Store[(Artifacts and manifest)]
    Truth[Test ground truth] --> Eval[Test evaluation]
    Train --> Eval
    Eval --> Store
    Store --> Service[FleetService]
    Service --> API[FastAPI]
    API --> UI[React dashboard]
    API -->|export| JSON[Precomputed JSON]
    JSON --> Static[Static demo]
```

Ground truth enters only at test evaluation. The live API and the static export share one service,
so both show the same numbers. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Stack:** Python 3.10, pandas, scikit-learn, XGBoost, PyTorch (CPU), SHAP, FastAPI, Pydantic ·
React, TypeScript, Vite, Tailwind CSS, Recharts · pytest, Ruff, Vitest, Playwright, GitHub Actions.

## Installation

You need Python 3.10 to 3.12 and Node.js 22. No GPU is used.

**Windows (PowerShell)**

```powershell
git clone https://github.com/m4cherif/ai-predictive-maintenance.git
cd ai-predictive-maintenance
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

**Linux**

```bash
git clone https://github.com/m4cherif/ai-predictive-maintenance.git
cd ai-predictive-maintenance
python3.10 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Train and run

```bash
python -m turbofan_pdm all       # download, validate, cross-validate, train, evaluate, report
cd frontend && npm ci && npm run build && cd ..
python -m turbofan_pdm serve     # http://127.0.0.1:8000, API docs at /docs
```

Cross-validation results are cached. Add `--force` to `all` to recompute them. If the NASA download
stalls, fetch the archive in a browser and run
`python -m turbofan_pdm prepare --archive path/to/CMAPSSData.zip`.

For frontend development, keep `serve` running and start `npm run dev` in `frontend/`.

## API example

```bash
curl http://127.0.0.1:8000/api/v1/engines/34
```

```json
{"engine_id":34,"observed_cycles":203,"predicted_rul":6.39,"rul_low":1.6,"rul_high":10.3,
 "anomaly_score":0.7074,"anomaly_persistent":true,"risk_band":"critical","escalated":false,
 "model":"xgboost"}
```

`POST /api/v1/predict` runs live inference on a history you supply. See [docs/API.md](docs/API.md).

## Static demo

```bash
python -m turbofan_pdm export    # writes frontend/public-static/demo
cd frontend
npm run build:static             # output in dist-static/
npm run preview:static           # http://localhost:4173
```

The page states that its predictions are precomputed. Planning rules are applied in the browser,
because they are simple arithmetic on those predictions. The output works on any static host. It
contains NASA sensor histories, so read the [redistribution note](docs/DATASET.md#redistribution)
before publishing it.

## Tests

```bash
ruff check . && pytest
cd frontend
npm run lint && npm run typecheck && npm test
npx playwright install chromium && npm run e2e   # needs a static build
```

Tests cover leakage (changing the future must not change past features), the NASA score, agreement
between the Python and TypeScript planners, artifact tampering, and all seven pages in both themes
at desktop and mobile sizes. CI uses small synthetic fixtures, which the UI labels as synthetic.

## Repository structure

```text
src/turbofan_pdm/   data, features, models, evaluation, anomaly, planning, export
backend/app/        FastAPI application
frontend/           React dashboard, unit tests and browser tests
configs/            fd001.yaml (main) and ci.yaml (synthetic)
scripts/            independent audit and notebook builder
notebooks/          executed data exploration
tests/              Python tests
docs/               technical documentation and screenshots
reports/            generated tables and figures
data/, artifacts/   created locally, not committed
```

## Limitations

- **Predictions are often late.** XGBoost overestimates remaining life for 55 of 100 test engines,
  including 24 of the 33 with 50 cycles or fewer left (by up to 14.5 cycles). The worst errors are
  33 and 35 cycles late. [Details](docs/METHODOLOGY.md#late-predictions).
- FD001 is simulated, with one operating condition and one fault mode.
- 100 test engines give wide confidence intervals.
- Targets are capped at 125 cycles, so longer remaining lives cannot be told apart.
- There are no anomaly labels, so no detection accuracy is reported.
- Planning thresholds, hours and capacity are assumptions.

## Possible next steps

- Extend to FD002 to FD004, with normalisation for each operating condition.
- Replace the empirical ranges with conformal prediction.
- Tune the LSTM and compare it with a temporal convolutional network.
- Monitor input drift in the API.

## Data and licence

The data is NASA's C-MAPSS Turbofan Engine Degradation Simulation:

> A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine
> Run-to-Failure Simulation", PHM08, Denver, 2008.

NASA lists it as public with no licence specified, so this repository does not include it. The
project code is under the [MIT License](LICENSE). Dependencies keep their own licences.

## Author

Mohamed Cherif · [github.com/m4cherif](https://github.com/m4cherif)
