# Reproducibility

## Commands

```bash
python -m turbofan_pdm prepare          # dataset only
python -m turbofan_pdm all --force      # everything, ignoring cached cross-validation
python -m turbofan_pdm report           # tables and figures from saved artifacts
python scripts/independent_audit.py     # separate check of the headline result
```

`report` also writes the metric tables in the README and in these documents.

## Environment

Results were produced on Windows 11 with an Intel Core i7-1355U, 16 GB RAM and Python 3.10.11.
`requirements-lock.txt` lists the exact package versions. To install them:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

The lock file was created on Windows and has not been tested on Linux. If it does not resolve
there, use `pip install -e ".[dev]"`.

## Cost

A full first run took 7.5 minutes with four threads and peaked at 0.6 GB of memory. Models train
one after another. Change `threads` in `configs/fd001.yaml` to use more cores.

## Determinism

The seed is 42 for folds, endpoints, models and the bootstrap. Repeated runs on this machine gave
the same metrics to the reported precision. Other hardware, thread counts or library versions can
change the last digits, mainly for the LSTM. Timings vary between runs.

Cached cross-validation is reused only when the configuration hash matches. The hash covers all
settings that affect training. It does not cover source code, so use `--force` after code changes.

## Synthetic mode

`configs/ci.yaml` runs the whole pipeline in seconds on invented data:

```bash
python -m turbofan_pdm --config configs/ci.yaml all
```

Its artifacts carry `data_source: synthetic`, and the dashboard shows a warning on every page. The
numbers mean nothing.

## Notebook

```bash
pip install -e ".[notebook]"
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb
```
