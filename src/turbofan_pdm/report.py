"""Generate Markdown tables and figures from saved artifacts. No number is typed by hand."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import dataset
from .artifacts import ArtifactStore
from .config import PROJECT_ROOT, Config
from .io import write_json
from .schema import CYCLE, ID, SENSOR_INFO
from .service import FleetService

BLUE, ORANGE, GREY, INK = "#2370cd", "#f47230", "#c2c2c2", "#33383f"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GREY,
            "axes.labelcolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.grid": True,
            "grid.color": "#e7e7e7",
            "axes.axisbelow": True,
            "figure.dpi": 130,
            "savefig.bbox": "tight",
            "legend.frameon": False,
        }
    )


def _size(n: int) -> str:
    if n < 1000:
        return f"{n} B"
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} kB"


def results_table(perf: dict) -> str:
    header = (
        "| Model | CV RMSE | Test RMSE (95% CI) | Test MAE | Test R² | NASA score (sum) "
        "| Train time | Latency (median) | Size |\n|---|---|---|---|---|---|---|---|---|"
    )
    rows = []
    for m in (m for m in perf["models"] if m["primary"]):
        name = f"**{m['label']} (selected)**" if m["id"] == perf["selected"] else m["label"]
        t, b = m["test"], m["test_bootstrap"]
        rows.append(
            f"| {name} | {m['cv']['rmse']:.2f} | {t['rmse']:.2f} "
            f"({b['rmse_low']:.1f}–{b['rmse_high']:.1f}) | {t['mae']:.2f} | {t['r2']:.3f} "
            f"| {t['nasa_score']:,.0f} | {m['training']['seconds']:.1f} s "
            f"| {m['latency_ms']['median']:.1f} ms | {_size(m['size_bytes'])} |"
        )
    return "\n".join([header, *rows])


def ablation_table(perf: dict) -> str:
    by_id = {m["id"]: m for m in perf["models"]}
    rows = [
        "| Model | CV RMSE capped | CV RMSE uncapped | Test RMSE capped | Test RMSE uncapped "
        "| Test NASA capped | Test NASA uncapped |\n|---|---|---|---|---|---|---|"
    ]
    for m in perf["models"]:
        other = by_id.get(f"{m['id']}_uncapped")
        if m["primary"] and other:
            rows.append(
                f"| {m['label']} | {m['cv']['rmse']:.2f} | {other['cv']['rmse']:.2f} "
                f"| {m['test']['rmse']:.2f} | {other['test']['rmse']:.2f} "
                f"| {m['test']['nasa_score']:,.0f} | {other['test']['nasa_score']:,.0f} |"
            )
    return "\n".join(rows) if len(rows) > 1 else "_Ablation not run in this configuration._"


def detail_table(perf: dict) -> str:
    rows = [
        "| Model | CV RMSE, RUL ≤ cap | CV fold RMSE range | RMSE difference to selected (95% CI) "
        "| Bias | Late share | 80% band coverage |\n|---|---|---|---|---|---|---|"
    ]
    for m in (m for m in perf["models"] if m["primary"]):
        b, t = m["test_bootstrap"], m["test"]
        diff = (
            "–" if m["id"] == perf["selected"] else f"{b['diff_low']:+.1f} to {b['diff_high']:+.1f}"
        )
        rows.append(
            f"| {m['label']} | {m['cv_within_cap']['rmse']:.2f} "
            f"| {min(m['cv_fold_rmse']):.1f}–{max(m['cv_fold_rmse']):.1f} | {diff} "
            f"| {t['bias']:+.1f} | {t['late_share']:.0%} | {m['band_coverage']:.0%} |"
        )
    return "\n".join(rows)


def _rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(error))))


def gap_table(perf: dict, oof: pd.DataFrame) -> str:
    """Compare validation and test error of the selected model on like-for-like subsets."""
    key = perf["selected"]
    meta = next(m for m in perf["models"] if m["id"] == key)
    cap = meta["rul_cap"]
    if cap is None:
        return "_The selected model has no target cap._"
    val_y, val_p = oof["rul"].to_numpy(), oof[key].to_numpy()
    test_y, test_p = np.array(perf["actual"]), np.array(perf["predicted"][key])

    def row(name: str, value, fmt: str) -> str:
        return f"| {name} | {value(val_y, val_p):{fmt}} | {value(test_y, test_p):{fmt}} |"

    def subset(y, p, mask) -> float:
        return _rmse((p - y)[mask]) if mask.any() else 0.0

    def excess_share(y, p) -> float:
        squared = np.square(p - y)
        return float(squared[y > cap].sum() / squared.sum())

    rows = [
        f"| {meta['label']} | Validation | Test |\n|---|---|---|",
        row("Endpoints", lambda y, p: len(y), ","),
        row("Longest actual RUL", lambda y, p: y.max(), ".0f"),
        row(f"Share with RUL above {cap}", lambda y, p: np.mean(y > cap), ".0%"),
        row("RMSE, all endpoints", lambda y, p: _rmse(p - y), ".2f"),
        row(f"RMSE, RUL up to {cap}", lambda y, p: subset(y, p, y <= cap), ".2f"),
        row(f"RMSE, RUL above {cap}", lambda y, p: subset(y, p, y > cap), ".2f"),
        row(f"Share of squared error from RUL above {cap}", excess_share, ".0%"),
        row(
            f"RMSE of a perfect model that never exceeds {cap}",
            lambda y, p: _rmse(np.maximum(y - cap, 0)),
            ".2f",
        ),
    ]
    return "\n".join(rows)


def late_table(perf: dict) -> str:
    """Late predictions of the selected model on the test set, by actual RUL."""
    y = np.array(perf["actual"])
    error = np.array(perf["predicted"][perf["selected"]]) - y
    rows = [
        "| Actual RUL | Engines | Predicted late | Late by more than 10 | Largest late error |\n"
        "|---|---|---|---|---|"
    ]
    for low, high in [(0, 25), (26, 50), (51, 75), (76, 100), (101, None), (0, None)]:
        mask = (y >= low) & (y <= (high or np.inf))
        if not mask.any():
            continue
        e = error[mask]
        name = "All" if (low, high) == (0, None) else f"{low}+" if high is None else f"{low}–{high}"
        rows.append(
            f"| {name} | {len(e)} | {(e > 0).sum()} | {(e > 10).sum()} "
            f"| {max(e.max(), 0):.1f} cycles |"
        )
    return "\n".join(rows)


def _figures(cfg: Config, perf: dict, service: FleetService, out: Path) -> None:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    train = dataset.load_train(cfg)
    lifetimes = train.groupby(ID)[CYCLE].max()

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(lifetimes, bins=20, color=BLUE, rwidth=0.92)
    ax.axvline(lifetimes.median(), color=INK, ls="--", lw=1.5)
    ax.annotate(
        f"median {lifetimes.median():.0f}",
        (lifetimes.median(), ax.get_ylim()[1] * 0.93),
        xytext=(5, 0),
        textcoords="offset points",
    )
    ax.set(title="Training engine lifetimes", xlabel="Cycles to failure", ylabel="Engines")
    fig.savefig(out / "lifetimes.png")
    plt.close(fig)

    sensors = service.anomaly.sensors
    rul = lifetimes.loc[train[ID]].to_numpy() - train[CYCLE].to_numpy()
    cols = 4
    n_rows = -(-len(sensors) // cols)
    fig, axes = plt.subplots(n_rows, cols, figsize=(12, 2.3 * n_rows), sharex=True, squeeze=False)
    for ax, s in zip(axes.flat, sensors, strict=False):
        grouped = train[s].groupby(rul)
        median = grouped.median().iloc[:200]
        ax.fill_between(
            median.index,
            grouped.quantile(0.1).iloc[:200],
            grouped.quantile(0.9).iloc[:200],
            color=BLUE,
            alpha=0.15,
            lw=0,
        )
        ax.plot(median.index, median, color=BLUE, lw=1.8)
        ax.set_title(f"{s}  {SENSOR_INFO[s][0]} [{SENSOR_INFO[s][2]}]", fontsize=9)
    axes.flat[0].invert_xaxis()
    for ax in list(axes.flat)[len(sensors) :]:
        ax.set_visible(False)
    fig.supxlabel("Cycles before failure (median and 10th–90th percentile of training engines)")
    fig.tight_layout()
    fig.savefig(out / "sensor_trends.png")
    plt.close(fig)

    actual = np.array(perf["actual"])
    primary = [m for m in perf["models"] if m["primary"] and m["kind"] != "median"]
    fig, axes = plt.subplots(
        1, len(primary), figsize=(3.2 * len(primary), 3.5), sharey=True, squeeze=False
    )
    top = max(actual.max(), *(max(perf["predicted"][m["id"]]) for m in primary)) * 1.05
    for ax, m in zip(axes.flat, primary, strict=True):
        ax.plot([0, top], [0, top], color=GREY, lw=1.5, ls="--")
        ax.scatter(actual, perf["predicted"][m["id"]], s=22, color=BLUE, ec="white", lw=0.6)
        ax.set(title=f"{m['label']}\nRMSE {m['test']['rmse']:.1f}", xlabel="Actual RUL (cycles)")
        ax.set(xlim=(0, top), ylim=(0, top))
    axes.flat[0].set_ylabel("Predicted RUL (cycles)")
    fig.tight_layout()
    fig.savefig(out / "predicted_vs_actual.png")
    plt.close(fig)

    if perf["lstm_loss"]:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        epochs = [h["epoch"] for h in perf["lstm_loss"]]
        ax.plot(epochs, [h["train_rmse"] for h in perf["lstm_loss"]], color=BLUE, label="Training")
        ax.plot(
            epochs,
            [h["validation_rmse"] for h in perf["lstm_loss"]],
            color=ORANGE,
            label="Validation (held-out engines)",
        )
        ax.set(title="LSTM loss", xlabel="Epoch", ylabel="RMSE to training target (cycles)")
        ax.legend()
        fig.savefig(out / "lstm_loss.png")
        plt.close(fig)

    imp = service.explain_global()["sources"][:12][::-1]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    labels = [
        f"{i['source']} {SENSOR_INFO[i['source']][0]}"
        if i["source"] in SENSOR_INFO
        else i["source"]
        for i in imp
    ]
    ax.barh(labels, [i["importance"] for i in imp], color=BLUE, height=0.6)
    ax.set(title="XGBoost: mean |SHAP| by source", xlabel="Cycles")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "shap_importance.png")
    plt.close(fig)


def inject(path: Path, tag: str, content: str) -> None:
    """Replace the text between <!-- tag:start --> and <!-- tag:end --> markers."""
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"(<!-- {tag}:start -->).*?(<!-- {tag}:end -->)", re.S)
    new = pattern.sub(lambda m: f"{m[1]}\n{content}\n{m[2]}", text)
    if new != text:
        path.write_text(new, encoding="utf-8", newline="\n")


def write_reports(cfg: Config) -> Path:
    service = FleetService(cfg)
    perf = service.performance()
    store = ArtifactStore(cfg.paths.artifacts_dir)
    out = cfg.paths.reports_dir
    synthetic = cfg.data.source == "synthetic"
    banner = "> **SYNTHETIC FIXTURE DATA. These are not NASA results.**\n\n" if synthetic else ""
    tables = {
        "results": results_table(perf),
        "ablation": ablation_table(perf),
        "detail": detail_table(perf),
        "gap": gap_table(perf, pd.read_csv(store.verify("cv/oof.csv"))),
        "late": late_table(perf),
    }
    cv_seconds = sum(sum(r["fit_seconds"]) for r in store.json("cv/cv.json")["results"].values())
    reused = " (cached cross-validation reused)" if perf["resources"]["cv_reused"] else ""
    text = f"""# Evaluation report

{banner}Generated by `python -m turbofan_pdm report` from artifact version \
`{store.manifest["artifact_version"]}` (config `{store.manifest["config_hash"]}`).

- Selection rule: {perf["selection"]["rule"]}.
- Cross-validation: {perf["cv"]["folds"]} engine-grouped folds, {perf["cv"]["engines"]} engines, \
{perf["cv"]["endpoints"]} endpoints.
- Test protocol: {perf["test_protocol"]} ({len(perf["actual"])} engines).

## Primary models

{tables["results"]}

## Uncertainty and bias

{tables["detail"]}

## Capped versus uncapped training target

{tables["ablation"]}

## Why validation and test RMSE differ

{tables["gap"]}

## Late predictions on the test set

{tables["late"]}

## Resources

Cross-validation model fitting: {cv_seconds / 60:.1f} minutes in total. Last run{reused}: \
{perf["resources"]["seconds"] / 60:.1f} minutes, peak memory \
{perf["resources"]["peak_rss_mb"] / 1000:.2f} GB, mean {perf["resources"]["mean_cores"]:.1f} cores.
"""
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.md").write_text(text, encoding="utf-8", newline="\n")
    write_json(
        out / "metrics.json",
        {
            "data_source": cfg.data.source,
            "selected": perf["selected"],
            "selection": perf["selection"],
            "models": [{k: v for k, v in m.items() if k != "info"} for m in perf["models"]],
        },
    )
    _figures(cfg, perf, service, out / "figures")
    if not synthetic:
        for name in ("README.md", "docs/MODEL_CARD.md", "docs/METHODOLOGY.md"):
            for tag, content in tables.items():
                inject(PROJECT_ROOT / name, tag, content)
    return out
