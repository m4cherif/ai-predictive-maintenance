"""Command line entry point: ``python -m turbofan_pdm <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .artifacts import ArtifactError
from .config import load_config
from .dataset import DatasetError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="turbofan_pdm", description=__doc__)
    parser.add_argument("--config", help="YAML config (default: configs/fd001.yaml)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="download, verify, validate and cache the dataset")
    p.add_argument("--force", action="store_true", help="download again")
    p.add_argument("--archive", type=Path, help="use a local CMAPSSData.zip instead")
    p = sub.add_parser("all", help="prepare, cross-validate, select, train, evaluate, report")
    p.add_argument("--force", action="store_true", help="ignore cached cross-validation")
    sub.add_parser("report", help="regenerate Markdown tables and figures")
    p = sub.add_parser("export", help="write precomputed JSON for the static demo")
    p.add_argument("--out", type=Path, default=Path("frontend/public-static/demo"))
    p = sub.add_parser("serve", help="run the FastAPI application")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("matplotlib", "PIL", "shap", "numba", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        cfg = load_config(args.config)
        if args.command == "prepare":
            from .dataset import prepare

            report = prepare(cfg, force=args.force, archive=args.archive)
            print(f"train: {report['train']}\ntest:  {report['test']}")
            print(f"constant: {report['constant']}  near-constant: {report['near_constant']}")
        elif args.command == "all":
            from .pipeline import run_all
            from .report import write_reports

            run_all(cfg, force=args.force)
            write_reports(cfg)
        elif args.command == "report":
            from .report import write_reports

            write_reports(cfg)
        elif args.command == "export":
            from .export import export_static

            print(export_static(cfg, args.out))
        elif args.command == "serve":
            import uvicorn
            from app.main import create_app

            uvicorn.run(create_app(cfg), host=args.host, port=args.port)
    except (DatasetError, ArtifactError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
