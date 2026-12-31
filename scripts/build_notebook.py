"""Build notebooks/01_exploration.ipynb. The notebook only calls the package.

Usage: python scripts/build_notebook.py
       jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(
        "# FD001 exploration\n\nReads the validated dataset and uses the same feature code as "
        "training. Only training engines are explored, so the test set stays untouched.\n\n"
        "Run `python -m turbofan_pdm prepare` first."
    ),
    code(
        "import matplotlib.pyplot as plt\nimport pandas as pd\n\n"
        "from turbofan_pdm.config import load_config\n"
        "from turbofan_pdm.dataset import load_train, load_validation\n"
        "from turbofan_pdm.features import FeatureSpec, build_features\n"
        "from turbofan_pdm.schema import SENSOR_INFO\n"
        "from turbofan_pdm.targets import compute_rul\n\n"
        "cfg = load_config()\ntrain = load_train(cfg)\nreport = load_validation(cfg)\n"
        "report['train'], report['constant'], report['near_constant']"
    ),
    md("## Lifetimes\n\nEngines fail after very different numbers of cycles."),
    code("train.groupby('engine_id')['cycle'].max().describe().round(1)"),
    md(
        "## Which sensors move with remaining life?\n\n"
        "Spearman correlation between each informative sensor and uncapped RUL."
    ),
    code(
        "spec = FeatureSpec.fit(train, cfg.features, cfg.data.near_constant_share)\n"
        "rul = compute_rul(train)\n"
        "corr = train[spec.sensors].corrwith(rul, method='spearman').sort_values()\n"
        "corr.rename(lambda s: f'{s} {SENSOR_INFO[s][0]}').round(2)"
    ),
    md(
        "## Why cap the training target?\n\n"
        "Median rolling mean of Ps30 (s11) by remaining life. The curve is nearly flat far "
        "from failure, so sensors cannot tell RUL 200 from RUL 150."
    ),
    code(
        "features = build_features(train, spec)\n"
        "curve = features['s11_mean'].groupby(rul).median().loc[:250]\n"
        "ax = curve.plot(figsize=(8, 3), color='#2370cd')\n"
        "ax.axvline(cfg.target.rul_cap, color='#555', ls='--')\n"
        "ax.invert_xaxis()\n"
        "ax.set(xlabel='Remaining useful life (cycles)', ylabel='Ps30 (psia)')\nplt.show()"
    ),
    md("## Drift from an engine's own early life separates engines better than raw readings"),
    code(
        "near = rul <= cfg.target.rul_cap\n"
        "pd.DataFrame({\n"
        "    'raw reading': train.loc[near, spec.sensors].corrwith(rul[near], method='spearman'),\n"
        "    'rolling mean': features.loc[near, [f'{s}_mean' for s in spec.sensors]]\n"
        "        .set_axis(spec.sensors, axis=1).corrwith(rul[near], method='spearman'),\n"
        "    'drift': features.loc[near, [f'{s}_drift' for s in spec.sensors]]\n"
        "        .set_axis(spec.sensors, axis=1).corrwith(rul[near], method='spearman'),\n"
        "}).round(2)"
    ),
]
notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
for i, cell in enumerate(notebook.cells):
    cell.id = f"cell-{i}"
nbf.write(notebook, ROOT / "notebooks" / "01_exploration.ipynb")
