"""Column definitions for C-MAPSS files.

Sensor symbols and units follow Table 2 of Saxena et al. (2008). The readme shipped
with the archive only numbers the columns.
"""

from __future__ import annotations

ID = "engine_id"
CYCLE = "cycle"
SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = [ID, CYCLE, *SETTINGS, *SENSORS]

# id: (symbol, description, unit)
SENSOR_INFO: dict[str, tuple[str, str, str]] = {
    "s1": ("T2", "Total temperature at fan inlet", "°R"),
    "s2": ("T24", "Total temperature at LPC outlet", "°R"),
    "s3": ("T30", "Total temperature at HPC outlet", "°R"),
    "s4": ("T50", "Total temperature at LPT outlet", "°R"),
    "s5": ("P2", "Pressure at fan inlet", "psia"),
    "s6": ("P15", "Total pressure in bypass duct", "psia"),
    "s7": ("P30", "Total pressure at HPC outlet", "psia"),
    "s8": ("Nf", "Physical fan speed", "rpm"),
    "s9": ("Nc", "Physical core speed", "rpm"),
    "s10": ("epr", "Engine pressure ratio (P50/P2)", "–"),
    "s11": ("Ps30", "Static pressure at HPC outlet", "psia"),
    "s12": ("phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    "s13": ("NRf", "Corrected fan speed", "rpm"),
    "s14": ("NRc", "Corrected core speed", "rpm"),
    "s15": ("BPR", "Bypass ratio", "–"),
    "s16": ("farB", "Burner fuel–air ratio", "–"),
    "s17": ("htBleed", "Bleed enthalpy", "–"),
    "s18": ("Nf_dmd", "Demanded fan speed", "rpm"),
    "s19": ("PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    "s20": ("W31", "HPT coolant bleed", "lbm/s"),
    "s21": ("W32", "LPT coolant bleed", "lbm/s"),
}


def sensor_records(ids: list[str] | None = None) -> list[dict[str, str]]:
    return [
        {"id": s, "symbol": v[0], "description": v[1], "unit": v[2]}
        for s, v in SENSOR_INFO.items()
        if ids is None or s in ids
    ]
