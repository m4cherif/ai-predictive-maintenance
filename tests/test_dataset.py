import io
import zipfile

import numpy as np
import pytest

from turbofan_pdm import dataset
from turbofan_pdm.dataset import DatasetError, check_frame, low_information_columns, validate


def test_valid_dataset_reports_structure(frames):
    train, test, rul = frames
    report = validate(train, test, rul, 0.95)
    assert report["train"]["engines"] == 10
    assert report["test"]["engines"] == 6
    assert "s1" in report["constant"] and "setting_3" in report["constant"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.assign(s2=d["s2"].where(d.index != 5)), "missing or non-finite"),
        (lambda d: d.assign(s2=d["s2"].where(d.index != 5, np.inf)), "missing or non-finite"),
        (lambda d: d.assign(s3=d["s3"].where(d.index != 5, -1.0)), "plausible limits"),
        (lambda d: d.drop(index=5), "cycles must start at 1"),
        (lambda d: d.drop(columns="s7"), "missing columns"),
        (lambda d: d.iloc[::-1], "cycles must start at 1"),
        (lambda d: d.iloc[:0], "no rows"),
    ],
)
def test_check_frame_rejects_bad_data(frames, mutate, message):
    with pytest.raises(DatasetError, match=message):
        check_frame(mutate(frames[0].copy()))


def test_duplicate_cycles_rejected(frames):
    bad = frames[0].copy()
    bad.loc[1, "cycle"] = 1
    with pytest.raises(DatasetError, match="duplicate"):
        check_frame(bad)


def test_misaligned_ground_truth_rejected(frames):
    train, test, rul = frames
    with pytest.raises(DatasetError, match="align"):
        validate(train, test, rul.iloc[:-1], 0.95)


def test_wrong_column_count(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("1 1 0.0 0.0 100\n")
    with pytest.raises(DatasetError, match="expected 26 columns"):
        dataset.read_cmapss(path)


def test_near_constant_detection(frames):
    df = frames[0].copy()
    df["s2"] = 1.0
    df.loc[0, "s2"] = 2.0
    result = low_information_columns(df, ["s1", "s2", "s3"], 0.95)
    assert result == {"constant": ["s1"], "near_constant": ["s2"]}


def test_tampered_archive_rejected(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name in dataset.FILE_SHA256:
            zf.writestr(name, "1 2 3\n")
    archive = tmp_path / "a.zip"
    archive.write_bytes(buffer.getvalue())
    with pytest.raises(DatasetError, match="Checksum mismatch"):
        dataset.download_nasa(tmp_path / "raw", archive=archive)
    assert not (tmp_path / "raw" / "train_FD001.txt").exists()


def test_download_failure_is_reported_after_retries(tmp_path, monkeypatch):
    calls = []

    def fail(*_, **__):
        calls.append(1)
        raise TimeoutError("stalled")

    monkeypatch.setattr(dataset.urllib.request, "urlopen", fail)
    with pytest.raises(DatasetError, match="--archive"):
        dataset.download_nasa(tmp_path / "raw")
    assert len(calls) == 3
