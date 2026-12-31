# Architecture

## Components

| Part | Location | Responsibility |
|---|---|---|
| Dataset | `src/turbofan_pdm/dataset.py` | Download, checksums, validation, cached tables |
| Targets | `targets.py` | RUL, engine splits, evaluation endpoints |
| Features | `features.py`, `sequences.py` | Causal features and LSTM windows |
| Models | `models/` | One interface for five regressors |
| Pipeline | `pipeline.py` | Cross-validation, selection, training, evaluation |
| Artifacts | `artifacts.py` | Versioned manifest with SHA-256 per file |
| Service | `service.py` | Operational inference, shared by API and export |
| Planning | `maintenance.py` | Rules for the inspection queue |
| API | `backend/app/` | Validation, errors, logging, OpenAPI |
| Dashboard | `frontend/src/` | Seven pages, two data modes |

## Decisions

**One service for both modes.** `export.py` calls the real API in-process and saves each response.
The static demo reads those files through the same client functions as the live app, and a test
compares the two.

**The planner exists twice.** Users can change planning rules in the static demo, where there is
no server. `frontend/src/lib/planner.ts` mirrors `maintenance.py`. Both are tested against
`tests/fixtures/planner_parity.json`, which Python generates.

**Ground truth is kept apart.** It is cached in its own file and read only by `evaluate_test`. A
test replaces the loader with a failure and then runs every operational method. The API exposes
ground truth only through `/models/performance`, and a browser test checks that operational pages
never request it.

**Degraded start.** The API starts without trained artifacts. `/health` then reports `degraded`,
data endpoints return 503 with the command to run, and the service loads once artifacts exist.

**Artifact safety.** XGBoost uses its own format, and LSTM weights load with `weights_only=True`.
Scikit-learn models use joblib, which can run code when loaded. Files must match the manifest
hashes, which catches corruption and accidental swaps. It does not protect against someone who can
rewrite the manifest, so load only artifacts you trained. No endpoint accepts a file path.

**XGBoost is pinned below 3.1.** SHAP 0.49 is the last release for Python 3.10 and cannot read the
newer model format. SHAP 0.49 also reports a wrong expected value for these models: it omits the
mean tree output. The baseline therefore comes from XGBoost's own TreeSHAP bias term, and a test
checks that contributions add up to the prediction.
