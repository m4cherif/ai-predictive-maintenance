"""Versioned artifact directory guarded by a SHA-256 manifest.

Layout: <artifacts_dir>/manifest.json plus model, anomaly and report files. Files are
loaded only when listed in the manifest and byte-identical to what training wrote.
This catches corruption and accidental swaps. It does not authenticate artifacts from
a third party: joblib files can execute code, so only load artifacts you trained.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .dataset import sha256_file
from .io import read_json, write_json

SCHEMA_VERSION = 1


class ArtifactError(RuntimeError):
    """Artifacts are missing, incompatible or modified."""


def write_manifest(root: Path, metadata: dict) -> dict:
    files = {
        p.relative_to(root).as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "manifest.json" and "reports" not in p.parts
    }
    created = datetime.now(timezone.utc)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_version": created.strftime("%Y%m%dT%H%M%SZ"),
        "package_version": __version__,
        "created_utc": created.isoformat(timespec="seconds"),
        **metadata,
        "files": files,
    }
    write_json(root / "manifest.json", manifest)
    return manifest


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        path = self.root / "manifest.json"
        if not path.exists():
            raise ArtifactError("Trained artifacts not found. Run: python -m turbofan_pdm all")
        self.manifest = read_json(path)
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ArtifactError("Artifact schema version is not supported; retrain the models")

    def verify(self, name: str) -> Path:
        """Return the path of a manifest file (or directory) after checking its hash."""
        listed = self.manifest["files"]
        members = [f for f in listed if f == name or f.startswith(f"{name}/")]
        if not members:
            raise ArtifactError(f"Artifact '{name}' is not listed in the manifest")
        for member in members:
            path = self.root / member
            if not path.exists():
                raise ArtifactError(f"Artifact file '{member}' is missing")
            if sha256_file(path) != listed[member]["sha256"]:
                raise ArtifactError(f"Artifact file '{member}' failed its integrity check")
        return self.root / name

    def json(self, name: str) -> dict:
        return read_json(self.verify(name))

    def size(self, name: str) -> int:
        return sum(
            v["bytes"] for k, v in self.manifest["files"].items() if k.startswith(f"{name}/")
        )
