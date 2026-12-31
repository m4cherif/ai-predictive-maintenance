# API

Base URL: `http://127.0.0.1:8000/api/v1`. Interactive documentation is at `/docs` and the schema at
`/openapi.json`.

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | Readiness and artifact version |
| GET | `/meta` | Models, sensors, thresholds, default rules |
| GET | `/dataset` | Provenance, validation, exploration |
| GET | `/fleet/summary?model=` | Status counts and RUL distribution |
| GET | `/engines?model=` | Current state of every engine |
| GET | `/engines/{id}?model=` | Current state of one engine |
| GET | `/engines/{id}/sensors` | Sensor history |
| GET | `/engines/{id}/predictions` | RUL at every cycle, all models |
| GET | `/engines/{id}/anomalies` | Scores and sensor deviations |
| GET | `/engines/{id}/explanation` | SHAP values (XGBoost) |
| GET | `/explanations/global` | Overall feature importance |
| GET | `/anomalies` | Fleet ranking |
| GET | `/models/performance` | Benchmark, **includes ground truth** |
| POST | `/predict` | Live prediction for a supplied history |
| POST | `/maintenance/plan` | Inspection queue |
| POST | `/maintenance/plan.csv` | The same queue as CSV |
| POST | `/maintenance/scenarios` | Up to six rule sets compared |

`model` is one of `median`, `ridge`, `random_forest`, `xgboost`, `lstm`. The default is the
selected model.

## Predict

Send one engine's full history from cycle 1, without gaps. Each reading has 3 settings and 21
sensors, in dataset order. This sends the first two cycles of test engine 1:

```python
import httpx
import pandas as pd

rows = pd.read_csv("data/raw/test_FD001.txt", sep=r"\s+", header=None).head(2)
history = [
    {"cycle": int(r[1]), "settings": list(r[2:5]), "sensors": list(r[5:26])}
    for r in rows.to_numpy()
]
response = httpx.post("http://127.0.0.1:8000/api/v1/predict", json={"history": history})
print(response.json())
```

## Plan

Fields you leave out use the defaults. Thresholds must increase from critical to medium.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/maintenance/plan \
  -H "Content-Type: application/json" \
  -d '{"rules": {"capacity_per_period": 20}}'
```

## Errors

```json
{"error": {"code": "engine_not_found", "message": "Engine 9999 does not exist"}}
```

| Status | Code | Meaning |
|---|---|---|
| 404 | `engine_not_found`, `model_not_found`, `http_error` | Unknown resource |
| 422 | `validation_error` | Invalid request. `details` lists the fields |
| 422 | `invalid_history` | The history has gaps or implausible values |
| 503 | `artifacts_unavailable`, `dataset_unavailable` | Run the training pipeline |

## Configuration

Environment variables, or a `.env` file based on `.env.example`:

| Variable | Default |
|---|---|
| `PDM_CONFIG` | `configs/fd001.yaml` (only when running `uvicorn` directly) |
| `PDM_LOG_LEVEL` | `INFO` |
| `PDM_CORS_ORIGINS` | Vite development server |
| `PDM_SERVE_FRONTEND` | `true` |

The API has no authentication and listens on localhost by default. Add access control before you
expose it.
