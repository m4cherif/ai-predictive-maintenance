"""FastAPI application factory."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from turbofan_pdm import __version__
from turbofan_pdm.artifacts import ArtifactError
from turbofan_pdm.config import PROJECT_ROOT, Config, limit_threads, load_config
from turbofan_pdm.dataset import DatasetError
from turbofan_pdm.maintenance import plan_csv
from turbofan_pdm.schema import COLUMNS
from turbofan_pdm.service import FleetService, UnknownEngine, UnknownModel

from . import schemas as s
from .settings import Settings

log = logging.getLogger("app")


class ServiceProvider:
    """Loads the service on first use and retries after a failure, so that a server
    started before training becomes ready once artifacts exist."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._service: FleetService | None = None
        self._lock = threading.Lock()

    def get(self) -> FleetService:
        with self._lock:
            if self._service is None:
                service = FleetService(self.cfg)
                service.engines()  # warm the caches while holding the lock
                self._service = service
            return self._service


def get_service(request: Request) -> FleetService:
    return request.app.state.provider.get()


Service = Annotated[FleetService, Depends(get_service)]
EngineId = Annotated[int, Path(ge=1, le=100_000, description="Engine unit number")]
ModelId = Annotated[
    str | None, Query(alias="model", max_length=40, description="Defaults to the selected model")
]

router = APIRouter(prefix="/api/v1")


@router.get("/health", response_model=s.Health, tags=["system"])
def health(request: Request):
    """Readiness, including whether trained artifacts are available."""
    try:
        service = request.app.state.provider.get()
    except (ArtifactError, DatasetError) as exc:
        return s.Health(status="degraded", ready=False, detail=str(exc))
    m = service.manifest
    return s.Health(
        status="ok",
        ready=True,
        artifact_version=m["artifact_version"],
        selected_model=service.selected,
        data_source=m["data_source"],
    )


@router.get("/meta", response_model=s.Meta, tags=["system"])
def meta(service: Service):
    """Artifact version, available models, sensors and default planning rules."""
    return service.meta()


@router.get("/dataset", tags=["system"])
def dataset_info(service: Service) -> dict:
    """Dataset provenance, validation report and exploratory statistics."""
    return service.dataset_info()


@router.get("/fleet/summary", response_model=s.FleetSummary, tags=["fleet"])
def fleet_summary(service: Service, model: ModelId = None):
    return service.fleet_summary(model)


@router.get("/engines", response_model=s.EngineList, tags=["fleet"])
def engines(service: Service, model: ModelId = None):
    """Current state of every engine at its last observed cycle."""
    return service.engines(model)


@router.get("/engines/{engine_id}", response_model=s.EngineDetail, tags=["fleet"])
def engine(engine_id: EngineId, service: Service, model: ModelId = None):
    return service.engine(engine_id, model)


@router.get("/engines/{engine_id}/sensors", response_model=s.SensorHistory, tags=["fleet"])
def sensors(engine_id: EngineId, service: Service):
    """Observed readings and the healthy-reference mean and spread of each sensor."""
    return service.sensors(engine_id)


@router.get(
    "/engines/{engine_id}/predictions", response_model=s.PredictionHistory, tags=["prediction"]
)
def predictions(engine_id: EngineId, service: Service):
    """RUL estimate at every observed cycle. Each value uses only data up to that cycle."""
    return service.predictions(engine_id)


@router.get(
    "/engines/{engine_id}/explanation", response_model=s.Explanation, tags=["explainability"]
)
def explanation(engine_id: EngineId, service: Service):
    """TreeSHAP contributions for the XGBoost prediction at the last observed cycle."""
    return service.explain(engine_id)


@router.get("/explanations/global", tags=["explainability"])
def global_explanation(service: Service) -> dict:
    """Mean absolute SHAP values over a sample of training cycles (XGBoost)."""
    return service.explain_global()


@router.get("/engines/{engine_id}/anomalies", response_model=s.AnomalyHistory, tags=["anomaly"])
def anomalies(engine_id: EngineId, service: Service):
    return service.anomalies(engine_id)


@router.get("/anomalies", response_model=s.AnomalyRanking, tags=["anomaly"])
def anomaly_ranking(service: Service):
    """Fleet ranking by latest anomaly score."""
    return service.anomaly_ranking()


@router.post("/predict", response_model=s.PredictResponse, tags=["prediction"])
def predict(body: s.PredictRequest, service: Service):
    """Run live inference on a caller-supplied history that starts at cycle 1."""
    rows = [[1, r.cycle, *r.settings, *r.sensors] for r in body.history]
    return service.predict_history(pd.DataFrame(rows, columns=COLUMNS), body.model)


@router.get("/models/performance", tags=["evaluation"])
def performance(service: Service) -> dict:
    """Retrospective benchmark. The only endpoint that contains ground-truth RUL."""
    return service.performance()


@router.post("/maintenance/plan", response_model=s.Plan, tags=["maintenance"])
def plan(body: s.PlanRequest, service: Service):
    """Ranked inspection queue. All rules are illustrative assumptions."""
    return service.plan(body.rules, body.model)


@router.post("/maintenance/plan.csv", tags=["maintenance"], response_class=Response)
def plan_as_csv(body: s.PlanRequest, service: Service):
    return Response(
        plan_csv(service.plan(body.rules, body.model)),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="inspection_plan.csv"'},
    )


@router.post("/maintenance/scenarios", response_model=s.ScenarioResponse, tags=["maintenance"])
def scenarios(body: s.ScenarioRequest, service: Service):
    """Compare up to six rule sets on the same predictions."""
    plans = [(x.name, service.plan(x.rules, body.model)) for x in body.scenarios]
    return {
        "model": plans[0][1]["model"],
        "scenarios": [{"name": n, "summary": p["summary"]} for n, p in plans],
    }


def _error(status: int, code: str, message: str, details: list | None = None) -> JSONResponse:
    body = s.ErrorResponse(error=s.ErrorDetail(code=code, message=message, details=details))
    return JSONResponse(body.model_dump(exclude_none=True), status_code=status)


def _register_errors(app: FastAPI) -> None:
    @app.exception_handler(UnknownEngine)
    def _(request: Request, exc: UnknownEngine):
        return _error(404, "engine_not_found", f"Engine {exc.args[0]} does not exist")

    @app.exception_handler(UnknownModel)
    def _(request: Request, exc: UnknownModel):
        return _error(404, "model_not_found", "Unknown model id. See /api/v1/meta")

    @app.exception_handler(ArtifactError)
    def _(request: Request, exc: ArtifactError):
        log.error("artifact error: %s", exc)
        return _error(503, "artifacts_unavailable", str(exc))

    @app.exception_handler(DatasetError)
    def _(request: Request, exc: DatasetError):
        if request.method == "POST":
            return _error(422, "invalid_history", str(exc))
        log.error("dataset error: %s", exc)
        return _error(503, "dataset_unavailable", str(exc))

    @app.exception_handler(RequestValidationError)
    def _(request: Request, exc: RequestValidationError):
        details = [
            {"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
            for e in exc.errors()[:20]
        ]
        return _error(422, "validation_error", "The request is not valid", details)

    @app.exception_handler(StarletteHTTPException)
    def _(request: Request, exc: StarletteHTTPException):
        return _error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    def _(request: Request, exc: Exception):
        log.exception("unhandled error on %s", request.url.path)
        return _error(500, "internal_error", "Unexpected server error")


def create_app(cfg: Config | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    cfg = cfg or load_config(settings.config)
    logging.getLogger("app").setLevel(settings.log_level.upper())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        limit_threads(cfg.threads)
        try:
            app.state.provider.get()
        except (ArtifactError, DatasetError) as exc:
            log.warning("starting in degraded mode: %s", exc)
        yield

    app = FastAPI(
        title="Aircraft Engine Predictive Maintenance API",
        version=__version__,
        description=(
            "RUL prediction, anomaly detection and illustrative planning on NASA C-MAPSS "
            "simulation data. Research and education only; not certified for aviation use."
        ),
        lifespan=lifespan,
        responses={
            422: {"model": s.ErrorResponse},
            404: {"model": s.ErrorResponse},
            503: {"model": s.ErrorResponse},
        },
    )
    app.state.provider = ServiceProvider(cfg)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        log.info(
            "%s %s %d %.1f ms",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - start) * 1000,
        )
        return response

    _register_errors(app)
    app.include_router(router)
    dist = PROJECT_ROOT / "frontend" / "dist"
    if settings.serve_frontend and dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app
