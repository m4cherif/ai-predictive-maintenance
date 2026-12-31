"""Illustrative maintenance prioritisation.

Inputs are model predictions and anomaly indicators only. Ground-truth RUL has no
parameter here on purpose. Thresholds, hours and capacity are assumptions, not
aviation standards. frontend/src/lib/planner.ts mirrors this module for the static
demo; tests/fixtures/planner_parity.json keeps the two in step.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from dataclasses import dataclass

from .config import MaintenanceConfig

BANDS = ("critical", "high", "medium", "low")
CSV_FIELDS = [
    "rank",
    "engine_id",
    "risk_band",
    "predicted_rul",
    "anomaly_persistent",
    "escalated",
    "period",
    "due_cycle",
    "hours",
    "at_risk",
]


@dataclass(frozen=True)
class EngineState:
    engine_id: int
    predicted_rul: float
    anomaly_persistent: bool


def risk_band(rul: float, anomalous: bool, cfg: MaintenanceConfig) -> tuple[str, bool]:
    """Return (band, escalated). A persistent anomaly raises low or medium risk by one band."""
    if rul <= cfg.critical_rul:
        return "critical", False
    if rul <= cfg.high_rul:
        return "high", False
    band = "medium" if rul <= cfg.medium_rul else "low"
    if anomalous and cfg.escalate_on_anomaly:
        return BANDS[BANDS.index(band) - 1], True
    return band, False


def build_plan(engines: Sequence[EngineState], cfg: MaintenanceConfig) -> dict:
    """Rank engines by band then predicted RUL and fill planning periods to capacity.

    Low-risk engines stay out of the queue. An engine is "at risk" when its predicted
    RUL minus the safety margin runs out before the end of its assigned period.
    """
    banded = [(e, *risk_band(e.predicted_rul, e.anomaly_persistent, cfg)) for e in engines]
    counts = {b: sum(1 for _, band, _ in banded if band == b) for b in BANDS}
    queue = sorted(
        (item for item in banded if item[1] != "low"),
        key=lambda i: (BANDS.index(i[1]), i[0].predicted_rul, i[0].engine_id),
    )
    hours = {
        "critical": cfg.hours_critical,
        "high": cfg.hours_high,
        "medium": cfg.hours_medium,
    }
    items = []
    for rank, (engine, band, escalated) in enumerate(queue):
        period = rank // cfg.capacity_per_period + 1
        due = period * cfg.period_cycles
        items.append(
            {
                "rank": rank + 1,
                "engine_id": engine.engine_id,
                "risk_band": band,
                "predicted_rul": engine.predicted_rul,
                "anomaly_persistent": engine.anomaly_persistent,
                "escalated": escalated,
                "period": period,
                "due_cycle": due,
                "hours": hours[band],
                "at_risk": engine.predicted_rul - cfg.safety_margin_cycles < due,
            }
        )
    n_periods = items[-1]["period"] if items else 0
    periods = [
        {
            "period": p,
            "engines": sum(1 for i in items if i["period"] == p),
            "hours": sum(i["hours"] for i in items if i["period"] == p),
            "at_risk": sum(1 for i in items if i["period"] == p and i["at_risk"]),
        }
        for p in range(1, n_periods + 1)
    ]
    return {
        "assumptions": cfg.model_dump(),
        "summary": {
            "band_counts": counts,
            "queued": len(items),
            "periods": n_periods,
            "total_hours": sum(i["hours"] for i in items),
            "at_risk": sum(1 for i in items if i["at_risk"]),
        },
        "items": items,
        "periods": periods,
    }


def plan_csv(plan: dict) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, CSV_FIELDS, lineterminator="\r\n")
    writer.writeheader()
    for item in plan["items"]:
        row = {k: str(v).lower() if isinstance(v, bool) else v for k, v in item.items()}
        # Predictions carry two decimals, so both planner implementations print them exactly.
        writer.writerow({**row, "predicted_rul": f"{item['predicted_rul']:.2f}"})
    return buffer.getvalue()
