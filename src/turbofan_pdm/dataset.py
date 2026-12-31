"""Dataset acquisition, loading and validation."""

from __future__ import annotations

import hashlib
import io
import logging
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .io import read_json, write_json
from .schema import COLUMNS, CYCLE, ID, SENSORS, SETTINGS

log = logging.getLogger(__name__)

NASA_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
NASA_LANDING = "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"
ARCHIVE_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
FILE_SHA256 = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
MAX_ARCHIVE_BYTES = 50_000_000

# Generous physical plausibility limits: positive, finite, and far wider than FD001's range.
SENSOR_LIMITS = (0.0, 20_000.0)


class DatasetError(RuntimeError):
    """The dataset is missing, corrupt, or structurally invalid."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _fetch(url: str, attempts: int = 3) -> bytes:
    for attempt in range(1, attempts + 1):
        log.info("Downloading %s (attempt %d of %d)", url, attempt, attempts)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read(MAX_ARCHIVE_BYTES + 1)
        except OSError as exc:  # URLError, timeouts and connection resets
            log.warning("Download failed: %s", exc)
    raise DatasetError(
        f"Could not download {url}. Fetch it in a browser and run: "
        "python -m turbofan_pdm prepare --archive path/to/CMAPSSData.zip"
    )


def download_nasa(raw_dir: Path, force: bool = False, archive: Path | None = None) -> dict:
    """Fetch the official archive, verify checksums, and extract only the FD001 files."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = raw_dir / "provenance.json"
    present = all((raw_dir / name).exists() for name in FILE_SHA256)
    if present and provenance_path.exists() and not force:
        verify_files(raw_dir)
        log.info("Dataset already present and verified in %s", raw_dir)
        return read_json(provenance_path)

    payload = archive.read_bytes() if archive else _fetch(NASA_URL)
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise DatasetError("Archive is larger than expected; refusing to process it")
    digest = sha256_bytes(payload)
    if digest != ARCHIVE_SHA256:
        # The per-file hashes below are the binding check; a re-zipped archive is acceptable.
        log.warning("Archive SHA-256 %s differs from the recorded %s", digest, ARCHIVE_SHA256)

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for name, expected in FILE_SHA256.items():
            content = zf.read(name)
            if sha256_bytes(content) != expected:
                raise DatasetError(f"Checksum mismatch for {name}")
            (raw_dir / name).write_bytes(content)

    provenance = {
        "source": "nasa",
        "source_url": NASA_URL,
        "landing_page": NASA_LANDING,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archive_sha256": digest,
        "file_sha256": FILE_SHA256,
        "license_note": "Catalogued by NASA as access level 'public'; licence 'not specified'.",
    }
    write_json(provenance_path, provenance)
    return provenance


def verify_files(raw_dir: Path) -> None:
    for name, expected in FILE_SHA256.items():
        path = raw_dir / name
        if not path.exists():
            raise DatasetError(f"Missing {path}. Run: python -m turbofan_pdm prepare")
        if sha256_file(path) != expected:
            raise DatasetError(f"Checksum mismatch for {name}")


def read_cmapss(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DatasetError(f"Missing {path}. Run: python -m turbofan_pdm prepare")
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise DatasetError(f"{path.name}: expected {len(COLUMNS)} columns, found {df.shape[1]}")
    df.columns = COLUMNS
    return df.astype({ID: int, CYCLE: int, **dict.fromkeys(SETTINGS + SENSORS, float)})


def read_rul(path: Path) -> pd.Series:
    if not path.exists():
        raise DatasetError(f"Missing {path}. Run: python -m turbofan_pdm prepare")
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != 1:
        raise DatasetError(f"{path.name}: expected one column")
    # Row k of the RUL file belongs to test engine k (1-based), per the dataset readme.
    return pd.Series(df[0].to_numpy(float), index=np.arange(1, len(df) + 1), name="rul")


def check_frame(df: pd.DataFrame, label: str = "data") -> None:
    """Raise if a unit/cycle table violates an assumption the pipeline depends on."""
    missing_cols = [c for c in COLUMNS if c not in df.columns]
    if missing_cols:
        raise DatasetError(f"{label}: missing columns {missing_cols}")
    if df.empty:
        raise DatasetError(f"{label}: no rows")
    values = df[COLUMNS].to_numpy(float)
    if not np.isfinite(values).all():
        raise DatasetError(f"{label}: missing or non-finite values")
    if df.duplicated([ID, CYCLE]).any():
        raise DatasetError(f"{label}: duplicate engine/cycle rows")
    first = df.groupby(ID)[CYCLE].first()
    steps = df.groupby(ID)[CYCLE].diff().dropna()
    if not (first == 1).all() or not (steps == 1).all():
        raise DatasetError(f"{label}: cycles must start at 1 and increase by 1 per engine")
    if (df[ID] != df[ID].cummax()).any():
        raise DatasetError(f"{label}: engine rows are not contiguous")
    sensors = df[SENSORS].to_numpy()
    if sensors.min() < SENSOR_LIMITS[0] or sensors.max() > SENSOR_LIMITS[1]:
        raise DatasetError(f"{label}: sensor values outside plausible limits {SENSOR_LIMITS}")


def low_information_columns(
    df: pd.DataFrame, columns: list[str], near_constant_share: float
) -> dict[str, list[str]]:
    """Constant columns, and columns where one value covers more than the given share of rows."""
    constant, near = [], []
    for col in columns:
        counts = df[col].value_counts(normalize=True)
        if len(counts) == 1:
            constant.append(col)
        elif counts.iloc[0] > near_constant_share:
            near.append(col)
    return {"constant": constant, "near_constant": near}


def validate(
    train: pd.DataFrame, test: pd.DataFrame, rul: pd.Series, near_constant_share: float
) -> dict:
    """Validate all three tables and return a serialisable report."""
    check_frame(train, "train")
    check_frame(test, "test")
    test_ids = test[ID].unique()
    if len(rul) != len(test_ids) or set(rul.index) != set(test_ids):
        raise DatasetError("RUL ground truth does not align one-to-one with test engines")
    if (rul < 0).any() or not np.isfinite(rul).all():
        raise DatasetError("RUL ground truth contains invalid values")
    low_info = low_information_columns(train, SETTINGS + SENSORS, near_constant_share)
    lo, hi = train[SENSORS].min(), train[SENSORS].max()
    outside = ((test[SENSORS] < lo) | (test[SENSORS] > hi)).sum()

    def describe(df: pd.DataFrame) -> dict:
        lengths = df.groupby(ID)[CYCLE].max()
        return {
            "rows": len(df),
            "engines": int(lengths.size),
            "cycles_min": int(lengths.min()),
            "cycles_median": float(lengths.median()),
            "cycles_max": int(lengths.max()),
        }

    return {
        "checks": {
            "expected_columns": len(COLUMNS),
            "missing_values": 0,
            "duplicate_engine_cycles": 0,
            "cycles_contiguous_from_one": True,
            "ground_truth_aligned": True,
        },
        "train": describe(train),
        "test": describe(test),
        "constant": low_info["constant"],
        "near_constant": low_info["near_constant"],
        "sensor_ranges": {
            s: {"min": float(lo[s]), "max": float(hi[s]), "std": float(train[s].std())}
            for s in SENSORS
        },
        "test_values_outside_train_range": {s: int(n) for s, n in outside.items() if n},
    }


def prepare(cfg: Config, force: bool = False, archive: Path | None = None) -> dict:
    """Acquire, validate and cache the dataset. Returns the validation report."""
    raw = cfg.paths.raw_dir
    if cfg.data.source == "synthetic":
        from .synthetic import write_synthetic

        provenance = write_synthetic(raw, seed=cfg.seed)
    else:
        provenance = download_nasa(raw, force=force, archive=archive)
    subset = cfg.data.subset
    train = read_cmapss(raw / f"train_{subset}.txt")
    test = read_cmapss(raw / f"test_{subset}.txt")
    rul = read_rul(raw / f"RUL_{subset}.txt")
    report = validate(train, test, rul, cfg.data.near_constant_share)
    report["provenance"] = provenance

    out = cfg.paths.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv.gz", index=False)
    test.to_csv(out / "test.csv.gz", index=False)
    # Ground truth is stored apart from sensor data so operational code never loads it.
    rul.rename_axis(ID).to_csv(out / "test_ground_truth.csv")
    write_json(out / "validation.json", report)
    return report


def _load(cfg: Config, name: str) -> pd.DataFrame:
    path = cfg.paths.processed_dir / name
    if not path.exists():
        raise DatasetError(f"Missing {path.name}. Run: python -m turbofan_pdm prepare")
    return pd.read_csv(path)


def load_train(cfg: Config) -> pd.DataFrame:
    return _load(cfg, "train.csv.gz")


def load_test(cfg: Config) -> pd.DataFrame:
    return _load(cfg, "test.csv.gz")


def load_ground_truth(cfg: Config) -> pd.Series:
    """Test RUL. Only the final evaluation step may call this."""
    return _load(cfg, "test_ground_truth.csv").set_index(ID)["rul"]


def load_validation(cfg: Config) -> dict:
    path = cfg.paths.processed_dir / "validation.json"
    if not path.exists():
        raise DatasetError("Missing validation.json. Run: python -m turbofan_pdm prepare")
    return read_json(path)
