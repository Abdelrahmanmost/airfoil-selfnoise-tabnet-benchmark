# Complete Reproducibility Archive — NASA Airfoil Self-Noise Benchmark

## Manuscript
**Title:** TabNet-Driven Aeroacoustic Modeling: Bayesian Optimization and Explainable AI for Airfoil Self-Noise Prediction  
**Authors:** Abdelrahman Mostafa, Mira M. Suliman, Mofreh Milad, Amr A. Zamel, Mohamed Adel

## Complete Inventory of Archived Files (15 Files)
1. `airfoil_self_noise.dat` — Raw 1,503-row NASA RP-1218 dataset from the UCI Machine Learning Repository.
2. `fold_assignments.csv` — Exact row-by-row `config_id` (`0..105`), 5-fold configuration `fold` index (`0..4`, corresponding to Outer Folds 1–5 with `21, 21, 21, 21, and 22` spectra and `N = 300, 300, 301, 301, and 301` observations), and `is_benchmark_80_20_test` flag (`N = 301`).
3. `predictions_table1_panelA_fold4.csv` — Out-of-sample predictions across all 14 benchmarked models on Grouped Outer Fold 4 (`fold == 3`, `N = 301`, 21 spectra, `sigma_y^2 = 47.6030 dB^2`).
4. `predictions_table1_panelA_benchmark80_20.csv` — Out-of-sample predictions across all 14 benchmarked models on the Locked 80/20 Benchmark Split (`N = 301`, `sigma_y^2 = 47.6003 dB^2`).
5. `predictions_table1_panelB_holdouts.csv` — Out-of-sample predictions for `TabNet-Optimized`, `CatBoost-Opt`, and `MLP-Opt-L5` across all 5 physical regime holdouts (`vel_55_5`, `vel_71_3`, `chord_0_1524`, `chord_0_3048`, `angle_ge_15`).
6. `predictions_table3_nested_cv_oof.csv` — Complete 1,503-row out-of-fold predictions across all 5 outer folds (`Seeds 101–105`) for `TabNet-Optimized`, `CatBoost-Opt`, `MLP-Opt-L5`, `XGBoost-Opt`, and `LightGBM-Opt`.
7. `training_logs_fig3_fold4.csv` — Epoch-by-epoch training and inner-validation MSE trajectories (`Epochs 1–215`) used to generate Figure 3.
8. `optuna_and_random_search_trials.csv` — Trial-by-trial hyperparameter search logs (`50` Optuna TPE trials per tuned model + `50` Random Search trials for TabNet and MLP).
9. `shap_and_tabnet_masks_fold4.csv` — Observation-by-observation KernelSHAP values (`TabNet-Optimized` and `MLP-Opt-L5`) and `TabNet-Optimized` aggregated Sparsemax attention masks (`M_agg`) across all `N = 301` held-out observations on Grouped Fold 4 (Table 4).
10. `tabnet_mlp_parameter_audit.csv` — Tensor-by-tensor trainable parameter audit extracted via `named_parameters()` (`104,523` for `MLP-Opt-L5`; `83,640` active weights / `88,294` active w/ GBN / `101,744` total instantiated parameters for `TabNet-Optimized`, Table 2 & Table S2).
11. `aeroacoustic_scaling_predictions.csv` — Spectrum-by-spectrum Strouhal peaks (`argmax` and 3-point parabolic `log10(St)` interpolation) across all 91 well-resolved spectra (`>= 12` frequency bands), flagging the 19 attached `TBL-TE` spectra (`alpha <= 4.0 deg, c <= 0.1524 m`).
12. `verify_all_manuscript_numbers.py` — Automated verification script that loads the CSV files above and verifies every table cell, variance identity, Nadeau–Bengio `t`-test, parameter count, and SHAP/mask attribution.
13. `reproduce_airfoil_benchmark.py` — Reference implementation loading the deterministic 106-configuration 5-fold partition and verifying split sizes and variances.
14. `requirements.txt` — Pinned Python package versions.
15. `README_REPRODUCIBILITY.md` — This documentation file.
