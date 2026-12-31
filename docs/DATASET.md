# Dataset

## Provenance

| | |
|---|---|
| Name | C-MAPSS Turbofan Engine Degradation Simulation, subset FD001 |
| Publisher | NASA |
| Landing page | https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data |
| File | https://data.nasa.gov/docs/legacy/CMAPSSData.zip |
| First retrieved | 2026-12-31 |

No mirror was needed. NASA publishes no checksums, so these record the files as downloaded:

| File | SHA-256 |
|---|---|
| CMAPSSData.zip | `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f` |
| train_FD001.txt | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| test_FD001.txt | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| RUL_FD001.txt | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |

`python -m turbofan_pdm prepare` downloads the archive, extracts only these three files and stops
if a file hash differs.

## Structure

Each row has 26 columns: engine number, cycle, 3 operating settings and 21 sensors. The archive's
readme does not name the sensors. The names used here follow Table 2 of Saxena et al. (2008).

| | Training | Test |
|---|---|---|
| Engines | 100 | 100 |
| Rows | 20,631 | 13,096 |
| Cycles per engine | 128 to 362 | 31 to 303 |

Training engines run to failure. Test histories stop earlier, and `RUL_FD001.txt` gives the cycles
left for each test engine, in engine order.

## Validation

`prepare` stops on missing or non-finite values, duplicate engine-cycle pairs, cycles that do not
run 1, 2, 3 and so on, implausible sensor values, a wrong column count, or ground truth that does
not match the test engines. FD001 passes every check.

- Constant: `setting_3`, `s1`, `s5`, `s10`, `s16`, `s18`, `s19`.
- Near-constant (one value in more than 95% of rows): `s6`.

This leaves 14 sensors and 2 settings. During training the selection is learned from the fitting
engines, not hard-coded.

## Redistribution

NASA's catalogue lists the access level as "public" and the licence as "not specified". This
repository therefore excludes the raw files, the processed tables and the static demo export,
which contains test sensor histories. Aggregate metrics, figures and screenshots are included.
Confirm the terms with NASA before you publish the static demo.
