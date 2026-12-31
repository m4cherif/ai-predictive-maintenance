import csv
import inspect
import io
import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from turbofan_pdm.config import MaintenanceConfig
from turbofan_pdm.maintenance import EngineState, build_plan, plan_csv, risk_band

CFG = MaintenanceConfig(capacity_per_period=2, period_cycles=10, safety_margin_cycles=5)
FLEET = [
    EngineState(1, 120.0, False),
    EngineState(2, 15.0, False),
    EngineState(3, 45.0, True),
    EngineState(4, 8.25, True),
    EngineState(5, 80.0, True),
    EngineState(6, 80.0, False),
    EngineState(7, 120.0, True),
    EngineState(8, 20.0, False),
    EngineState(9, 24.99, False),
]
PARITY = Path(__file__).parent / "fixtures" / "planner_parity.json"


def test_band_boundaries_are_inclusive():
    assert risk_band(20, False, CFG) == ("critical", False)
    assert risk_band(20.01, False, CFG) == ("high", False)
    assert risk_band(50, False, CFG) == ("high", False)
    assert risk_band(90, False, CFG) == ("medium", False)
    assert risk_band(90.01, False, CFG) == ("low", False)


def test_anomaly_escalates_one_band_only_when_enabled():
    assert risk_band(80, True, CFG) == ("high", True)
    assert risk_band(120, True, CFG) == ("medium", True)
    assert risk_band(45, True, CFG) == ("high", False)
    off = CFG.model_copy(update={"escalate_on_anomaly": False})
    assert risk_band(80, True, off) == ("medium", False)


def test_queue_order_capacity_and_risk():
    plan = build_plan(FLEET, CFG)
    assert [i["engine_id"] for i in plan["items"]] == [4, 2, 8, 9, 3, 5, 6, 7]
    assert [i["period"] for i in plan["items"]] == [1, 1, 2, 2, 3, 3, 4, 4]
    assert max(p["engines"] for p in plan["periods"]) <= CFG.capacity_per_period
    at_risk = {i["engine_id"] for i in plan["items"] if i["at_risk"]}
    assert at_risk == {4, 8, 9}  # 8.25-5<10, 20-5<20, 24.99-5<20
    assert plan["summary"]["total_hours"] == sum(p["hours"] for p in plan["periods"])
    assert plan["summary"]["band_counts"] == {"critical": 3, "high": 3, "medium": 2, "low": 1}


def test_more_capacity_never_increases_risk():
    risks = [
        build_plan(FLEET, CFG.model_copy(update={"capacity_per_period": c}))["summary"]["at_risk"]
        for c in range(1, 9)
    ]
    assert risks == sorted(risks, reverse=True)


def test_empty_fleet():
    plan = build_plan([], CFG)
    assert plan["items"] == [] and plan["summary"]["periods"] == 0


def test_invalid_thresholds_rejected():
    with pytest.raises(ValidationError, match="critical_rul < high_rul"):
        MaintenanceConfig(critical_rul=60, high_rul=50)


def test_csv_has_one_row_per_item():
    plan = build_plan(FLEET, CFG)
    rows = list(csv.DictReader(io.StringIO(plan_csv(plan))))
    assert len(rows) == len(plan["items"])
    assert rows[0]["engine_id"] == "4" and rows[0]["risk_band"] == "critical"


def test_planner_has_no_ground_truth_input():
    assert list(inspect.signature(build_plan).parameters) == ["engines", "cfg"]
    assert set(EngineState.__dataclass_fields__) == {
        "engine_id",
        "predicted_rul",
        "anomaly_persistent",
    }


def test_parity_fixture_is_current():
    """The TypeScript planner is tested against this file. Set UPDATE_FIXTURES=1 to refresh."""
    cases = []
    rule_sets = [
        CFG,
        MaintenanceConfig(),
        MaintenanceConfig(escalate_on_anomaly=False, capacity_per_period=1, period_cycles=7),
    ]
    for rules in rule_sets:
        plan = build_plan(FLEET, rules)
        cases.append({"rules": rules.model_dump(), "plan": plan, "csv": plan_csv(plan)})
    payload = {"engines": [vars(e) for e in FLEET], "cases": cases}
    if os.environ.get("UPDATE_FIXTURES"):
        PARITY.parent.mkdir(exist_ok=True)
        PARITY.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    assert json.loads(PARITY.read_text(encoding="utf-8")) == json.loads(json.dumps(payload))
