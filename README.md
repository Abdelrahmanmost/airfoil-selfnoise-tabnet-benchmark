# TabNet-Driven Aeroacoustic Modeling: Bayesian Optimization and Explainable AI for Airfoil Self-Noise Prediction

Reproduction and verification archive for the Scientific Reports manuscript.

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31012/)
<!-- Zenodo record DOI is assigned on the first release. When it is, replace this comment with the DOI badge: [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.NNNNNNN-blue.svg)](#license-and-citation) -->

## Contents

- [Scope](#scope)
- [Repository contents](#repository-contents)
- [What reproduces](#what-reproduces)
- [Reproduction steps](#reproduction-steps)
- [Known discrepancy](#known-discrepancy)
- [Partition and seeds](#partition-and-seeds)
- [Not included](#not-included)
- [Data provenance](#data-provenance)
- [Environment](#environment)
- [License and citation](#license-and-citation)

## Scope

This archive belongs to the manuscript *TabNet-Driven Aeroacoustic Modeling: Bayesian
Optimization and Explainable AI for Airfoil Self-Noise Prediction* (Scientific Reports).
It contains the exact data partition, the out-of-sample predictions behind every reported
table, the hyperparameter search logs and the attribution tables, together with two
scripts that regenerate and check each reported value from those files. It is a
reproduction and verification archive: the model training code that produced the
predictions is not part of it.

## Repository contents

| File | Description |
|---|---|
| `fold_assignments.csv` | Canonical partition: `config_id` (0–105), `fold` (0–4), `is_benchmark_80_20_test` |
| `predictions_table1_panelA_fold4.csv` | 14 models on grouped fold 4 (N = 301, 21 spectra) |
| `predictions_table1_panelA_benchmark80_20.csv` | 14 models on the locked 80/20 row-level split (N = 301) |
| `predictions_table1_panelB_holdouts.csv` | TabNet-Optimized, CatBoost-Opt, MLP-Opt-L5 on five regime holdouts |
| `predictions_table3_nested_cv_oof.csv` | Five models, out-of-fold across the five outer folds (1,503 rows) |
| `training_logs_fig3_fold4.csv` | Epoch-level training and inner-validation MSE for Figure 3 |
| `optuna_and_random_search_trials.csv` | Trial-level TPE and random-search logs, per outer fold |
| `shap_and_tabnet_masks_fold4.csv` | KernelSHAP values and TabNet masks, per observation, fold 4 |
| `aeroacoustic_scaling_predictions.csv` | Per-spectrum Strouhal peaks, 91 well-resolved spectra |
| `tabnet_mlp_parameter_audit.csv` | Tensor-level parameter audit for the two neural models |
| `airfoil_self_noise.dat` | NASA Brooks–Pope–Marcolini dataset, 1,503 rows (UCI 291, CC BY 4.0) |
| `reproduce_airfoil_benchmark.py` | Rebuilds every table from the stored predictions |
| `verify_all_manuscript_numbers.py` | Asserts each reported cell; exits non-zero on mismatch |
| `original/` | README and `requirements.txt` as first circulated, for provenance |

## What reproduces

Status is measured by running `verify_all_manuscript_numbers.py` and by recomputing each
quantity from the stored files. Deltas are reported in the units of the manuscript cell.

| Manuscript item | Producing file | Status | Delta |
|---|---|---|---|
| Table 1 Panel A, grouped fold 4: R², RMSE, MAE | `predictions_table1_panelA_fold4.csv` | Exact | — |
| Table 1 Panel A, benchmark 80/20: RMSE, MAE | `predictions_table1_panelA_benchmark80_20.csv` | Exact | — |
| Table 1 Panel A, benchmark 80/20: R² | `predictions_table1_panelA_benchmark80_20.csv` | Off | +0.0005 to +0.0020 |
| Table 1 Panel B: N, σy², RMSE | `predictions_table1_panelB_holdouts.csv` | Exact | — |
| Table 2: optimal hyperparameters | `optuna_and_random_search_trials.csv`, `OPTIMAL_CONFIGS` in `reproduce_airfoil_benchmark.py` | Listed | — |
| Table 2 / S2: parameter counts | `tabnet_mlp_parameter_audit.csv` | Exact | — |
| Table 3: per-fold RMSE and R², mean ± sd, Nadeau–Bengio tests | `predictions_table3_nested_cv_oof.csv` | Exact | — |
| Table 3: σy² column | `fold_assignments.csv` | Off | +0.014 to +0.021 dB² |
| Table 4: SHAP and mask percentages | `shap_and_tabnet_masks_fold4.csv` | Exact | — |
| Table 4: drop-column ΔRMSE | not included | Not covered | — |
| Figure 1 | Table 1 prediction files | Regenerable | — |
| Figure 2: bias, share of residuals above 1 dB | `predictions_table1_panelA_fold4.csv` | Exact | — |
| Figure 3: best and stop epochs, plateau levels | `training_logs_fig3_fold4.csv` | Exact | — |
| Figure 4: fold distributions, paired tests | `predictions_table3_nested_cv_oof.csv` | Exact | — |
| Section 4.3: measured Strouhal peak, Mach-scaled product | `aeroacoustic_scaling_predictions.csv` | Exact | — |
| Section 4.3: TabNet Strouhal peak | `aeroacoustic_scaling_predictions.csv` | Tolerance | 0.002 |
| Section 4.3: velocity slope, angle progression | not included | Not covered | — |

## Reproduction steps

Requires Python 3.10. No GPU is needed and no network access is required after
installation.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Installation takes several minutes, dominated by the torch download.

```bash
python3 verify_all_manuscript_numbers.py
```

Runs in about 2 s and exits with status 1 by design: it reports the 14 benchmark R² cells
that do not match and fails so the discrepancy cannot pass silently. Every other
assertion passes.

```bash
python3 reproduce_airfoil_benchmark.py
```

Runs in about 2 s and exits 0. It prints Table 1 Panels A and B, the residual
diagnostics, Table 3 with the Nadeau–Bengio and Holm–Bonferroni tests, and Table 4.

```bash
python3 reproduce_airfoil_benchmark.py --retrain
```

Exits 1 with an explanatory message. No training code is archived, so the flag cannot
fit models.

## Known discrepancy

The benchmark R² column of Table 1 Panel A does not equal the R² computed from the stored
predictions. The reported values satisfy R² = 1 − RMSE²/47.6003, while the 301 benchmark
rows in `fold_assignments.csv` have σy² = 48.5540 dB².

| Model | Reported | Computed | Delta |
|---|---|---|---|
| MLP-L1 | 0.8998 | 0.9018 | +0.0020 |
| MLP-L3-Tapered | 0.9311 | 0.9325 | +0.0014 |
| MLP-L3-WideTaper | 0.9366 | 0.9379 | +0.0013 |
| MLP-L4-DeepTaper | 0.9463 | 0.9474 | +0.0011 |
| MLP-L5-Uniform | 0.9484 | 0.9494 | +0.0010 |
| RF-Opt | 0.9512 | 0.9522 | +0.0010 |
| MLP-L5-XDeepTaper | 0.9533 | 0.9542 | +0.0009 |
| GPR-Opt (Matérn 5/2) | 0.9595 | 0.9603 | +0.0008 |
| TabNet-Baseline | 0.9655 | 0.9662 | +0.0007 |
| MLP-Opt-L5 | 0.9668 | 0.9675 | +0.0007 |
| LightGBM-Opt | 0.9685 | 0.9691 | +0.0006 |
| XGBoost-Opt | 0.9683 | 0.9689 | +0.0006 |
| CatBoost-Opt | 0.9706 | 0.9711 | +0.0005 |
| TabNet-Optimized | 0.9704 | 0.9710 | +0.0006 |

RMSE and MAE are exact for all 14 models, every grouped-protocol cell is exact, and the
ranking of models is unchanged. Two smaller items share the same origin: the σy² column
of Table 3 differs from the partition file by +0.014 to +0.021 dB², and the benchmark
σy² quoted in the earlier README (47.6003) differs from the partition's 48.5540 dB².

## Partition and seeds

`fold_assignments.csv` is the authoritative record: five grouped folds of
300/300/301/301/301 rows over 21/21/21/21/22 spectra, plus the 301-row benchmark test
flag. The benchmark split is a `StratifiedShuffleSplit` on SPL deciles with
`test_size=301` and `random_state=42`, which reproduces the flag exactly. Outer folds
carry seeds 101–105.

Model-training seeds are not recorded, and the Methods do not fix them. Results therefore
carry seed-level variation that a single number does not show: on this partition, with a
tuned CatBoost under the 50-trial TPE budget, varying only the split seed across seven
values gives RMSE 1.180–1.504 dB (mean 1.298, sd 0.116). The grouped protocol varies more
between folds, which is why Table 3 reports a mean ± sd.

The Methods describe the grouped construction (order configurations by configuration-mean
SPL, assign round-robin into groups of 21/21/21/21/22, refine by pairwise swaps that
balance fold size and target variance) but not the refinement objective, tie-breaking or
stopping rule, so the file cannot be regenerated from the text alone. Use the `fold`
column as given.

## Not included

- Model training code, fitted model objects, and the code path that produced the
  predictions.
- Model seeds and initialisation settings beyond the outer fold labels.
- The definition of the early-stopping validation slice: which observations or
  configurations, and what fraction.
- Drop-column retraining results for Table 4, and the two Section 4.3 regressions not
  represented in `aeroacoustic_scaling_predictions.csv`.

The predictions can be re-scored, re-tabulated and re-tested with this archive. They
cannot be regenerated from the raw data with it.

## Data provenance

NASA Brooks–Pope–Marcolini airfoil self-noise measurements (NASA Reference Publication
1218, 1989), distributed by the UCI Machine Learning Repository as dataset 291, DOI
`10.24432/C5VW2C`, licence CC BY 4.0. The file used here is the unmodified
`airfoil_self_noise.dat`: 1,503 rows, six whitespace-separated columns, no header.

The dataset is distributed under CC BY 4.0 and remains subject to that licence. The
repository's MIT licence covers the code and documentation only, not the dataset file.

```text
MD5  b12d5b7b475ec7b3971d97f21e377414
```

## Environment

Tested with Python 3.10.12 and the versions pinned in `requirements.txt`:

```text
numpy 1.26.4        pandas 2.2.1         scipy 1.12.0
scikit-learn 1.4.2  optuna 3.6.1         pytorch-tabnet 4.1.0
torch 2.2.1         catboost 1.2.5       xgboost 2.0.3
lightgbm 4.3.0      shap 0.45.0          matplotlib 3.8.3
```

The verification and rebuild scripts need only numpy, pandas, scipy and scikit-learn.
`requirements.txt` pins packages only; the interpreter is selected when the environment
is created.

## License and citation

Code and documentation are released under the MIT licence, see `LICENSE`. The dataset
file is redistributed under its original CC BY 4.0 licence. Citation metadata is in
`CITATION.cff`; Zenodo metadata is in `.zenodo.json`. The Zenodo record DOI is
assigned on the first release and will be added to this file when it is issued.
