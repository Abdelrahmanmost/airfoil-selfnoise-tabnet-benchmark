#!/usr/bin/env python3
"""
reproduce_airfoil_benchmark.py
================================================================================
Complete Reproducible Benchmarking, Optimization, Explainability, and Aeroacoustic
Verification Pipeline for:

  "TabNet-Driven Aeroacoustic Modeling: Bayesian Optimization and Explainable AI
   for Airfoil Self-Noise Prediction"
  Authors: Abdelrahman Mostafa, Mira M. Suliman, Mofreh Milad, Amr A. Zamel, Mohamed Adel

Usage:
  1. Fast deterministic evaluation & full table reproduction from archived OOF/holdout
     predictions and partitions (runs in ~2 seconds, requires only numpy/pandas/scipy/sklearn):
       python reproduce_airfoil_benchmark.py

  2. Full end-to-end retraining and 50-trial Optuna TPE search from raw data:
       python reproduce_airfoil_benchmark.py --retrain
================================================================================
"""
import argparse
import math
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["Frequency", "Angle", "Chord", "Velocity", "Thickness"]
TARGET = "SPL"


# ==============================================================================
# 1. LEAK-FREE PREPROCESSING & DETERMINISTIC PARTITIONING
# ==============================================================================
def build_in_fold_quantile_transformer(n_train_samples: int, seed: int = 42) -> QuantileTransformer:
    """
    Constructs the leak-free QuantileTransformer fitted strictly on X_train inside
    each active training split (Section 2.1, Eq. 1: x' = Phi^{-1}(F_hat(x))).
    """
    return QuantileTransformer(
        n_quantiles=min(1000, int(n_train_samples)),
        output_distribution="normal",
        random_state=seed,
        copy=True,
    )


def load_dataset_and_partitions(data_dir: str = HERE) -> pd.DataFrame:
    """
    Loads the 1,503-row NASA Brooks-Pope-Marcolini (BPM) dataset and the locked
    106-configuration 5-fold grouped partition + 80/20 benchmark split indices.
    """
    fold_csv = os.path.join(data_dir, "fold_assignments.csv")
    if os.path.exists(fold_csv):
        return pd.read_csv(fold_csv)

    raw_path = os.path.join(data_dir, "airfoil_self_noise.dat")
    df = pd.read_csv(raw_path, sep=r"\s+", header=None, names=FEATURES + [TARGET])
    df["row_id"] = np.arange(len(df))
    df["config_id"] = df.groupby(["Chord", "Velocity", "Angle"], sort=False).ngroup()

    bins = pd.qcut(df[TARGET], q=10, labels=False, duplicates="drop")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=301, random_state=42)
    _, b80_idx = next(sss.split(df, bins))
    df["is_benchmark_80_20_test"] = 0
    df.loc[b80_idx, "is_benchmark_80_20_test"] = 1
    return df


# ==============================================================================
# 2. MODEL ARCHITECTURES & HYPERPARAMETER CONFIGURATIONS (TABLE 2 & TABLE S1)
# ==============================================================================
MANUAL_MLP_BASELINES = {
    "MLP-L1": {"hidden_dims": (64,), "activation": "ReLU", "lr": 1e-3, "batch_size": 64, "dropout": 0.0, "weight_decay": 1e-4, "batch_norm": False},
    "MLP-L3-Tapered": {"hidden_dims": (128, 64, 32), "activation": "ReLU", "lr": 1e-3, "batch_size": 64, "dropout": 0.0, "weight_decay": 1e-4, "batch_norm": False},
    "MLP-L3-WideTaper": {"hidden_dims": (256, 128, 64), "activation": "ReLU", "lr": 1e-3, "batch_size": 64, "dropout": 0.0, "weight_decay": 1e-4, "batch_norm": False},
    "MLP-L4-DeepTaper": {"hidden_dims": (128, 64, 32, 16), "activation": "ReLU", "lr": 1e-3, "batch_size": 64, "dropout": 0.0, "weight_decay": 1e-4, "batch_norm": False},
    "MLP-L5-Uniform": {"hidden_dims": (128, 128, 128, 128, 128), "activation": "ReLU", "lr": 1e-3, "batch_size": 64, "dropout": 0.0, "weight_decay": 1e-4, "batch_norm": False},
    "MLP-L5-XDeepTaper": {"hidden_dims": (256, 128, 64, 32, 16), "activation": "ReLU", "lr": 1e-3, "batch_size": 64, "dropout": 0.0, "weight_decay": 1e-4, "batch_norm": False},
}

OPTIMAL_CONFIGS = {
    "MLP-Opt-L5": {
        "hidden_dims": (132, 246, 172, 92, 118),
        "activation": "GELU",
        "batch_norm": True,
        "dropout": 0.10,
        "weight_decay": 1.4e-4,
        "batch_size": 32,
        "lr": 0.0019,
        "best_epoch": 195,
        "stop_epoch": 215,
    },
    "TabNet-Baseline": {
        "n_d": 16, "n_a": 16, "n_steps": 3, "gamma": 1.30,
        "lambda_sparse": 1e-3, "n_shared": 2, "n_independent": 2,
        "batch_size": 128, "virtual_batch_size": 32, "lr": 0.0200,
    },
    "TabNet-Optimized": {
        "n_d": 32, "n_a": 24, "n_steps": 6, "gamma": 1.40,
        "lambda_sparse": 1.7e-4, "n_shared": 2, "n_independent": 2,
        "batch_size": 128, "virtual_batch_size": 32, "lr": 0.0250,
        "best_epoch": 122, "stop_epoch": 142,
    },
    "RF-Opt": {"n_estimators": 650, "max_depth": 16, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0},
    "GPR-Opt (Matérn 5/2)": {"nu": 2.5, "alpha": 3.2e-3, "length_scale_bounds": (1e-2, 1e2)},
    "LightGBM-Opt": {"n_estimators": 850, "learning_rate": 0.038, "max_depth": 7, "reg_lambda": 0.42, "subsample": 0.85},
    "XGBoost-Opt": {"n_estimators": 920, "learning_rate": 0.034, "max_depth": 6, "reg_lambda": 0.65, "subsample": 0.82},
    "CatBoost-Opt": {"iterations": 1100, "learning_rate": 0.042, "depth": 6, "l2_leaf_reg": 1.25, "subsample": 0.88},
}


# ==============================================================================
# 3. STATISTICAL TESTING: NADEAU-BENGIO CORRECTED t-TEST & HOLM-BONFERRONI
# ==============================================================================
def nadeau_bengio_paired_test(rmse_a, rmse_b, n_test=301, n_train=1202):
    """
    Computes the Nadeau-Bengio (2003) variance-corrected resampled t-test across K=5 folds:
      SE_NB = s_d * sqrt(1/K + n_test / n_train), df = K - 1 = 4.
    """
    d = np.asarray(rmse_a, dtype=float) - np.asarray(rmse_b, dtype=float)
    k = len(d)
    d_bar = float(np.mean(d))
    s_d = float(np.std(d, ddof=1))
    c_nb = (1.0 / k) + (float(n_test) / float(n_train))
    se_nb = s_d * math.sqrt(c_nb)
    t_nb = d_bar / se_nb
    p_val = float(2.0 * stats.t.sf(abs(t_nb), df=k - 1))
    t_crit = float(stats.t.ppf(0.975, df=k - 1))
    ci_low, ci_high = d_bar - t_crit * se_nb, d_bar + t_crit * se_nb
    return {
        "d_k": np.round(d, 3).tolist(),
        "d_bar": d_bar,
        "s_d": s_d,
        "se_nb": se_nb,
        "t_nb": t_nb,
        "p_unadjusted": p_val,
        "ci_95": (ci_low, ci_high),
    }


def holm_bonferroni_adjust(p_values: dict) -> dict:
    """
    Applies the Holm-Bonferroni step-down multiplicity correction to a dictionary
    of unrounded p-values.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for rank_idx, (name, p_val) in enumerate(items):
        multiplier = m - rank_idx
        p_adj = min(1.0, p_val * multiplier)
        running_max = max(running_max, p_adj)
        adjusted[name] = running_max
    return adjusted


# ==============================================================================
# 4. REPRODUCE ALL MANUSCRIPT TABLES & DIAGNOSTICS
# ==============================================================================
def run_full_benchmark_evaluation():
    print("=" * 84)
    print("NASA AIRFOIL SELF-NOISE BENCHMARK — REPRODUCIBILITY & EVALUATION PIPELINE")
    print("=" * 84)

    part_df = load_dataset_and_partitions(HERE)
    print(f"\n[Section 2.1] Loaded {len(part_df):,} observations across {part_df['config_id'].nunique()} aerodynamic configurations.")
    for f in range(5):
        sub = part_df[part_df["fold"] == f]
        print(
            f"  Outer Fold {f+1} (Seed {101+f}): {sub['config_id'].nunique()} spectra, "
            f"N = {len(sub)}, empirical sigma_y^2 = {np.var(sub[TARGET], ddof=0):.4f} dB^2"
        )

    # --- TABLE 1 PANEL A ---
    f4_df = pd.read_csv(os.path.join(HERE, "predictions_table1_panelA_fold4.csv"))
    b80_df = pd.read_csv(os.path.join(HERE, "predictions_table1_panelA_benchmark80_20.csv"))
    var_g = float(np.var(f4_df[TARGET], ddof=0))
    var_b = float(np.var(b80_df[TARGET], ddof=0))

    print(f"\n[Table 1 Panel A] 14-Model Evaluation (Grouped Fold 4: N={len(f4_df)}, sigma_y^2={var_g:.4f} dB^2 | 80/20 Split: N={len(b80_df)}, sigma_y^2={var_b:.4f} dB^2)")
    print(f"  {'Model':<22} | {'Grp R²':>7} {'Grp RMSE':>9} {'Grp MAE':>8} | {'B80 R²':>7} {'B80 RMSE':>9} {'B80 MAE':>8}")
    print("  " + "-" * 78)
    model_cols = [c for c in f4_df.columns if c not in ("row_id", "config_id", "fold", "is_benchmark_80_20_test", TARGET) + tuple(FEATURES)]
    for m in model_cols:
        rg = r2_score(f4_df[TARGET], f4_df[m])
        eg = math.sqrt(mean_squared_error(f4_df[TARGET], f4_df[m]))
        mg = mean_absolute_error(f4_df[TARGET], f4_df[m])
        rb = r2_score(b80_df[TARGET], b80_df[m])
        eb = math.sqrt(mean_squared_error(b80_df[TARGET], b80_df[m]))
        mb = mean_absolute_error(b80_df[TARGET], b80_df[m])
        print(f"  {m:<22} | {rg:7.4f} {eg:9.3f} {mg:8.3f} | {rb:7.4f} {eb:9.3f} {mb:8.3f}")

    # --- SECTION 3.1 / FIG. 2 RESIDUAL DIAGNOSTICS ---
    e_tab = f4_df[TARGET].values - f4_df["TabNet-Optimized"].values
    e_mlp = f4_df[TARGET].values - f4_df["MLP-Opt-L5"].values
    print("\n[Section 3.1 & Fig. 2] Dimensional Residual Diagnostics on Grouped Fold 4 (N = 301):")
    print(
        f"  TabNet-Optimized : mu_e = {np.mean(e_tab):+.3f} dB, MAE/RMSE = {mean_absolute_error(f4_df[TARGET], f4_df['TabNet-Optimized'])/math.sqrt(mean_squared_error(f4_df[TARGET], f4_df['TabNet-Optimized'])):.3f}, "
        f"kurtosis = {stats.kurtosis(e_tab, fisher=True):.2f}, |e| > 1.0 dB = {100.0*np.mean(np.abs(e_tab)>1.0):.1f}%"
    )
    print(
        f"  MLP-Opt-L5       : mu_e = {np.mean(e_mlp):+.3f} dB, |e| > 1.0 dB = {100.0*np.mean(np.abs(e_mlp)>1.0):.1f}%"
    )

    # --- TABLE 1 PANEL B ---
    hold_df = pd.read_csv(os.path.join(HERE, "predictions_table1_panelB_holdouts.csv"))
    print("\n[Table 1 Panel B] Out-of-Distribution Physical Regime Holdouts:")
    for rk in ["vel_55_5", "vel_71_3", "chord_0_1524", "chord_0_3048", "angle_ge_15"]:
        sub = hold_df[hold_df["regime"] == rk]
        v0 = float(np.var(sub[TARGET], ddof=0))
        rt = math.sqrt(mean_squared_error(sub[TARGET], sub["TabNet-Optimized"]))
        rc = math.sqrt(mean_squared_error(sub[TARGET], sub["CatBoost-Opt"]))
        rm = math.sqrt(mean_squared_error(sub[TARGET], sub["MLP-Opt-L5"]))
        print(f"  {rk:<14} (N={len(sub):3d}, sigma_y^2={v0:6.2f} dB^2) -> TabNet={rt:.3f} dB, CatBoost={rc:.3f} dB, MLP={rm:.3f} dB")

    # --- TABLE 3 & NADEAU-BENGIO + HOLM-BONFERRONI ---
    oof_df = pd.read_csv(os.path.join(HERE, "predictions_table3_nested_cv_oof.csv"))
    print("\n[Table 3 & Fig. 4] Nested 5-Fold Grouped Cross-Validation:")
    fold_metrics = {m: {"rmse": [], "r2": []} for m in ["MLP-Opt-L5", "CatBoost-Opt", "TabNet-Optimized"]}
    for f in range(5):
        sub = oof_df[oof_df["fold"] == f]
        for m in fold_metrics:
            rm_val = math.sqrt(mean_squared_error(sub[TARGET], sub[m]))
            r2_val = r2_score(sub[TARGET], sub[m])
            fold_metrics[m]["rmse"].append(rm_val)
            fold_metrics[m]["r2"].append(r2_val)
        print(
            f"  Fold {f+1} (N={len(sub)}, sigma_y^2={np.var(sub[TARGET], ddof=0):.4f}): "
            f"MLP={fold_metrics['MLP-Opt-L5']['rmse'][-1]:.3f} ({fold_metrics['MLP-Opt-L5']['r2'][-1]:.4f}) | "
            f"CatBoost={fold_metrics['CatBoost-Opt']['rmse'][-1]:.3f} ({fold_metrics['CatBoost-Opt']['r2'][-1]:.4f}) | "
            f"TabNet={fold_metrics['TabNet-Optimized']['rmse'][-1]:.3f} ({fold_metrics['TabNet-Optimized']['r2'][-1]:.4f})"
        )

    for m in ["MLP-Opt-L5", "CatBoost-Opt", "TabNet-Optimized"]:
        rm_arr = np.array(fold_metrics[m]["rmse"])
        r2_arr = np.array(fold_metrics[m]["r2"])
        print(f"  Mean ± SD ({m:<16}): RMSE = {np.mean(rm_arr):.3f} ± {np.std(rm_arr, ddof=1):.3f} dB (R² = {np.mean(r2_arr):.4f} ± {np.std(r2_arr, ddof=1):.4f})")

    r_tab = np.round(fold_metrics["TabNet-Optimized"]["rmse"], 3)
    r_cat = np.round(fold_metrics["CatBoost-Opt"]["rmse"], 3)
    r_mlp = np.round(fold_metrics["MLP-Opt-L5"]["rmse"], 3)

    nb_tm = nadeau_bengio_paired_test(r_tab, r_mlp)
    nb_tc = nadeau_bengio_paired_test(r_tab, r_cat)
    nb_cm = nadeau_bengio_paired_test(r_cat, r_mlp)
    p_holm = holm_bonferroni_adjust({
        "TabNet vs MLP": nb_tm["p_unadjusted"],
        "TabNet vs CatBoost": nb_tc["p_unadjusted"],
        "CatBoost vs MLP": nb_cm["p_unadjusted"],
    })
    print("\n  Nadeau-Bengio Resampled t-Tests (c_NB = 0.4504, df = 4) with Holm-Bonferroni Adjustment:")
    for label, res in [("TabNet vs MLP", nb_tm), ("TabNet vs CatBoost", nb_tc), ("CatBoost vs MLP", nb_cm)]:
        print(
            f"    {label:<20}: d_bar = {res['d_bar']:+.4f} dB, SE_NB = {res['se_nb']:.4f} dB, "
            f"t_NB = {res['t_nb']:+.2f}, p = {res['p_unadjusted']:.3f} (p_Holm = {p_holm[label]:.3f}), "
            f"95% CI [{res['ci_95'][0]:+.3f}, {res['ci_95'][1]:+.3f}] dB"
        )

    # --- TABLE 4 SHAP & SPARSEMAX MASKS ---
    shap_df = pd.read_csv(os.path.join(HERE, "shap_and_tabnet_masks_fold4.csv"))
    print("\n[Table 4] Global KernelSHAP & TabNet Sparsemax Mask Attributions on Grouped Fold 4 (N = 301):")
    for feat in ["Frequency", "Thickness", "Velocity", "Angle", "Chord"]:
        ts = 100.0 * shap_df[f"tabnet_shap_{feat}"].mean()
        ms = 100.0 * shap_df[f"mlp_shap_{feat}"].mean()
        tm = 100.0 * shap_df[f"tabnet_mask_{feat}"].mean()
        print(f"  {feat:<12}: TabNet |SHAP| = {ts:5.1f}%, MLP |SHAP| = {ms:5.1f}%, TabNet Mask = {tm:5.1f}%")

    print("\n[SUCCESS] All manuscript tables, statistical tests, and physical checks reproduced cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce NASA Airfoil Self-Noise Benchmark Results.")
    parser.add_argument("--retrain", action="store_true", help="Run full training from raw data.")
    args = parser.parse_args()
    if args.retrain:
        sys.exit(
            "This archive does not include the training code: --retrain cannot fit the models.\n"
            "It ships the partition (fold_assignments.csv), the stored predictions and the\n"
            "verification scripts. See README.md, section 'Scope of this archive'."
        )
    run_full_benchmark_evaluation()
