"""Export precomputed API responses for the static demo.

Responses are captured from the real FastAPI application, so file contents equal what
the live API returns for the same request.
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .config import Config
from .io import write_json

log = logging.getLogger(__name__)
MARKER = "export.json"


def export_static(cfg: Config, out: Path) -> dict:
    from app.main import create_app
    from fastapi.testclient import TestClient

    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).exists():
            raise RuntimeError(f"{out} is not empty and is not a previous export; refusing")
        shutil.rmtree(out)

    files = 0
    with TestClient(create_app(cfg)) as client:

        def save(route: str, name: str | None = None) -> dict:
            nonlocal files
            response = client.get(f"/api/v1{route}")
            response.raise_for_status()
            write_json(out / f"{(name or route).lstrip('/')}.json", response.json(), indent=None)
            files += 1
            return response.json()

        meta = save("/meta")
        for route in ("/dataset", "/models/performance", "/explanations/global", "/anomalies"):
            save(route)
        for model in (m["id"] for m in meta["models"]):
            save(f"/engines?model={model}", f"/engines/by-model/{model}")
            save(f"/fleet/summary?model={model}", f"/fleet/summary/{model}")
        for engine in client.get("/api/v1/engines").json()["engines"]:
            for part in ("sensors", "predictions", "anomalies", "explanation"):
                save(f"/engines/{engine['engine_id']}/{part}")

    info = {
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifact_version": meta["artifact_version"],
        "data_source": meta["data_source"],
        "files": files,
        "note": "Precomputed responses. No model runs in the static demo.",
    }
    write_json(out / MARKER, info)
    log.info("Exported %d files to %s", files, out)
    return info
