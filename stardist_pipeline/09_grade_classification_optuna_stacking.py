#!/usr/bin/env python3
"""
grade_auc_v3.py — v3 pipeline: Grade classification on StarDist-resegmented features

Same framework as Phase 2 (grade_auc_phase2.py):
  - LASSO feature selection (C=0.1) inside each outer CV fold
  - Optuna hyperparameter tuning (75 trials, 3-fold inner CV)
  - RF, XGBoost, LightGBM, SVM-RBF + Stacking ensemble
  - 5-fold, 10-repeat stratified outer CV, seed=42

Input:  v3_reseg/results/slide_features_v3.csv
Output: v3_reseg/results/grade_auc_v3/
  - binary_auc_results_v3.csv
  - best_hyperparams_v3.json
  - comparison_v2_vs_v3.csv     (v3 vs Phase 2 head-to-head)
  - roc_curves_v3.png
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.feature_selection import SelectFromModel
from sklearn.base import clone
import optuna
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.stdout.reconfigure(line_buffering=True)

# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════
PROJECT    = "/mnt/lab/digitalpathology/noah_kidney_nuclei"
V3_ROOT    = os.path.join(PROJECT, "v3_reseg")
INPUT_CSV  = os.path.join(V3_ROOT, "results", "slide_features_v3.csv")
CLINICAL_TSV = os.path.join(PROJECT, "clinical.tsv")
OUT_DIR    = os.path.join(V3_ROOT, "results", "grade_auc_v3")
os.makedirs(OUT_DIR, exist_ok=True)

# Phase 2 results for comparison
PHASE2_BINARY = os.path.join(PROJECT, "results", "grade_auc_phase2",
                              "tuned_binary_auc_results.csv")

RANDOM_STATE   = 42
N_SPLITS       = 5
N_REPEATS      = 10
N_OPTUNA_TRIALS = 75
N_INNER_SPLITS = 3


# ═══════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════
def extract_case_id(slide_name):
    parts = str(slide_name).split("-")
    if len(parts) >= 3:
        return "-".join(parts[:3])
    return None


def load_grade_map(clinical_path):
    clin = pd.read_csv(clinical_path, sep="\t", low_memory=False)
    clin = clin[["cases.submitter_id", "diagnoses.tumor_grade"]].copy()
    clin.columns = ["case_id", "grade"]
    valid = clin[clin["grade"].isin(["G1", "G2", "G3", "G4"])].copy()
    grade_map = valid.drop_duplicates(subset="case_id", keep="first")
    return grade_map.set_index("case_id")["grade"].to_dict()


def load_data():
    grade_map = load_grade_map(CLINICAL_TSV)
    print(f"       {len(grade_map)} cases with valid grades")

    slide_df = pd.read_csv(INPUT_CSV, index_col="slide")
    print(f"       {slide_df.shape[0]} slides x {slide_df.shape[1]} features")

    slide_df["case_id"] = slide_df.index.map(extract_case_id)
    slide_df["grade"]   = slide_df["case_id"].map(grade_map)
    slide_df = slide_df[slide_df["grade"].notna()].copy()

    slide_df["binary_grade"] = slide_df["grade"].map(
        {"G1": 0, "G2": 0, "G3": 1, "G4": 1}
    )
    feature_cols = [c for c in slide_df.columns
                    if c not in ["case_id", "grade", "binary_grade", "grade_int"]]

    print(f"       {len(slide_df)} slides with grade labels")
    grade_counts = slide_df["grade"].value_counts().sort_index()
    for g, n in grade_counts.items():
        print(f"         {g}: {n} slides")

    return slide_df, feature_cols


def lasso_select(X_train, y_train, X_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    lasso = LogisticRegression(
        penalty="l1", solver="liblinear", max_iter=1000,
        class_weight="balanced", random_state=RANDOM_STATE, C=0.1,
    )
    selector = SelectFromModel(lasso, threshold="mean")
    selector.fit(X_train_s, y_train)

    X_train_sel = selector.transform(X_train_s)
    X_test_sel  = selector.transform(X_test_s)
    return X_train_sel, X_test_sel, selector.get_support()


# ═══════════════════════════════════════════════
# OPTUNA OBJECTIVES  (identical to Phase 2)
# ═══════════════════════════════════════════════
def rf_objective(trial, X_train, y_train):
    params = {
        "n_estimators":    trial.suggest_int("n_estimators", 200, 1000, step=100),
        "max_depth":       trial.suggest_int("max_depth", 5, 30),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features":    trial.suggest_categorical(
            "max_features", ["sqrt", "log2", 0.1, 0.2, 0.3, 0.5]),
        "class_weight":    "balanced",
        "random_state":    RANDOM_STATE,
        "n_jobs":          -1,
    }
    if trial.suggest_categorical("use_max_depth", [True, False]) is False:
        params["max_depth"] = None

    model = RandomForestClassifier(**params)
    cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True,
                         random_state=RANDOM_STATE)
    aucs = []
    for tr, te in cv.split(X_train, y_train):
        m = clone(model)
        m.fit(X_train[tr], y_train[tr])
        prob = m.predict_proba(X_train[te])[:, 1]
        aucs.append(roc_auc_score(y_train[te], prob))
    return np.mean(aucs)


def xgb_objective(trial, X_train, y_train):
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    spw = n_neg / max(n_pos, 1)

    params = {
        "n_estimators":    trial.suggest_int("n_estimators", 100, 800, step=50),
        "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth":       trial.suggest_int("max_depth", 3, 10),
        "subsample":       trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":       trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda":      trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "scale_pos_weight": spw,
        "eval_metric":     "logloss",
        "random_state":    RANDOM_STATE,
        "verbosity":       0,
        "n_jobs":          -1,
    }
    model = xgb.XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True,
                         random_state=RANDOM_STATE)
    aucs = []
    for tr, te in cv.split(X_train, y_train):
        m = clone(model)
        m.fit(X_train[tr], y_train[tr])
        prob = m.predict_proba(X_train[te])[:, 1]
        aucs.append(roc_auc_score(y_train[te], prob))
    return np.mean(aucs)


def lgb_objective(trial, X_train, y_train):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 800, step=50),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves":       trial.suggest_int("num_leaves", 15, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "class_weight":     "balanced",
        "random_state":     RANDOM_STATE,
        "verbose":          -1,
        "n_jobs":           -1,
    }
    model = lgb.LGBMClassifier(**params)
    cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True,
                         random_state=RANDOM_STATE)
    aucs = []
    for tr, te in cv.split(X_train, y_train):
        m = clone(model)
        m.fit(X_train[tr], y_train[tr])
        prob = m.predict_proba(X_train[te])[:, 1]
        aucs.append(roc_auc_score(y_train[te], prob))
    return np.mean(aucs)


def svm_objective(trial, X_train, y_train):
    params = {
        "C":     trial.suggest_float("C", 0.01, 100.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        "kernel":       "rbf",
        "probability":  True,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
    }
    model = SVC(**params)
    cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True,
                         random_state=RANDOM_STATE)
    aucs = []
    for tr, te in cv.split(X_train, y_train):
        m = clone(model)
        m.fit(X_train[tr], y_train[tr])
        prob = m.predict_proba(X_train[te])[:, 1]
        aucs.append(roc_auc_score(y_train[te], prob))
    return np.mean(aucs)


OBJECTIVES = {
    "RF_tuned":  rf_objective,
    "XGB_tuned": xgb_objective,
    "LGB_tuned": lgb_objective,
    "SVM_tuned": svm_objective,
}


# ═══════════════════════════════════════════════
# MODEL BUILDER
# ═══════════════════════════════════════════════
def build_model_from_params(model_name, params):
    if model_name == "RF_tuned":
        p = dict(params)
        use_max_depth = p.pop("use_max_depth", True)
        if not use_max_depth:
            p["max_depth"] = None
        return RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, **p)
    elif model_name == "XGB_tuned":
        return xgb.XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_STATE,
            verbosity=0, n_jobs=-1, **params)
    elif model_name == "LGB_tuned":
        return lgb.LGBMClassifier(
            class_weight="balanced", random_state=RANDOM_STATE,
            verbose=-1, n_jobs=-1, **params)
    elif model_name == "SVM_tuned":
        return SVC(
            kernel="rbf", probability=True, class_weight="balanced",
            random_state=RANDOM_STATE, **params)
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ═══════════════════════════════════════════════
# TUNING DRIVER
# ═══════════════════════════════════════════════
def tune_all_models(X_train, y_train):
    best_params = {}
    for model_name, obj_fn in OBJECTIVES.items():
        print(f"       Tuning {model_name} ({N_OPTUNA_TRIALS} trials) ...",
              end=" ", flush=True)
        t0 = time.time()
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(lambda trial: obj_fn(trial, X_train, y_train),
                       n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
        elapsed = time.time() - t0
        print(f"best inner AUC = {study.best_value:.4f}  ({elapsed:.0f}s)")
        best_params[model_name] = {
            "params": study.best_params,
            "best_inner_auc": round(study.best_value, 4),
        }
    return best_params


# ═══════════════════════════════════════════════
# OUTER CV EVALUATION
# ═══════════════════════════════════════════════
def evaluate_outer_cv(X, y):
    outer_cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)

    model_aucs    = {name: [] for name in list(OBJECTIVES.keys()) + ["Stacking"]}
    all_best_params = {name: [] for name in OBJECTIVES.keys()}
    n_selected_list = []

    # ROC data from first repeat only
    roc_data = {name: {"y_true": [], "y_prob": []} for name in model_aucs}

    fold_count  = 0
    total_folds = N_SPLITS * N_REPEATS
    current_params = None  # set on first fold of each repeat

    for train_idx, test_idx in outer_cv.split(X, y):
        fold_count += 1
        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test         = y[train_idx], y[test_idx]

        # LASSO feature selection inside fold
        X_train_sel, X_test_sel, _ = lasso_select(X_train_raw, y_train, X_test_raw)
        n_selected_list.append(X_train_sel.shape[1])

        if X_train_sel.shape[1] == 0:
            print(f"       Fold {fold_count}/{total_folds}: LASSO selected 0 features, skipping")
            continue

        if fold_count % 10 == 1 or fold_count == total_folds:
            print(f"       Fold {fold_count}/{total_folds} "
                  f"({X_train_sel.shape[1]} features selected) ...")

        repeat_idx     = (fold_count - 1) // N_SPLITS
        fold_in_repeat = (fold_count - 1) % N_SPLITS

        # Tune once per repeat (first fold), reuse for remaining folds
        if fold_in_repeat == 0:
            current_params = tune_all_models(X_train_sel, y_train)
            for name in OBJECTIVES.keys():
                all_best_params[name].append(current_params[name]["params"])

        # Evaluate each tuned model
        tuned_models = {}
        for name in OBJECTIVES.keys():
            params = current_params[name]["params"]
            model  = build_model_from_params(name, params)

            if name == "XGB_tuned":
                n_neg = np.sum(y_train == 0)
                n_pos = np.sum(y_train == 1)
                model.set_params(scale_pos_weight=n_neg / max(n_pos, 1))

            model.fit(X_train_sel, y_train)
            prob    = model.predict_proba(X_test_sel)[:, 1]
            auc_val = roc_auc_score(y_test, prob)
            model_aucs[name].append(auc_val)
            tuned_models[name] = model

            if repeat_idx == 0:
                roc_data[name]["y_true"].extend(y_test.tolist())
                roc_data[name]["y_prob"].extend(prob.tolist())

        # Stacking ensemble
        base_estimators = [
            ("rf",  build_model_from_params("RF_tuned",
                                            current_params["RF_tuned"]["params"])),
            ("xgb", build_model_from_params("XGB_tuned",
                                            current_params["XGB_tuned"]["params"])),
            ("lgb", build_model_from_params("LGB_tuned",
                                            current_params["LGB_tuned"]["params"])),
            ("svm", build_model_from_params("SVM_tuned",
                                            current_params["SVM_tuned"]["params"])),
        ]
        n_neg = np.sum(y_train == 0)
        n_pos = np.sum(y_train == 1)
        base_estimators[1][1].set_params(scale_pos_weight=n_neg / max(n_pos, 1))

        stacker = StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(
                C=1.0, class_weight="balanced",
                max_iter=2000, random_state=RANDOM_STATE),
            cv=5,
            passthrough=False,
            n_jobs=-1,
        )
        stacker.fit(X_train_sel, y_train)
        prob_stack  = stacker.predict_proba(X_test_sel)[:, 1]
        auc_stack   = roc_auc_score(y_test, prob_stack)
        model_aucs["Stacking"].append(auc_stack)

        if repeat_idx == 0:
            roc_data["Stacking"]["y_true"].extend(y_test.tolist())
            roc_data["Stacking"]["y_prob"].extend(prob_stack.tolist())

    avg_n_selected = np.mean(n_selected_list) if n_selected_list else 0
    return model_aucs, all_best_params, avg_n_selected, roc_data


# ═══════════════════════════════════════════════
# OUTPUTS
# ═══════════════════════════════════════════════
def save_results(model_aucs, all_best_params, avg_n_selected, roc_data):
    # 1. Binary AUC results
    rows = []
    for name, aucs in model_aucs.items():
        if not aucs:
            continue
        arr = np.array(aucs)
        rows.append({
            "model":      name,
            "n_features": round(avg_n_selected, 1),
            "mean_AUC":   round(arr.mean(), 4),
            "std_AUC":    round(arr.std(), 4),
            "CI_2.5":     round(np.percentile(arr, 2.5), 4),
            "CI_97.5":    round(np.percentile(arr, 97.5), 4),
            "n_folds":    len(aucs),
        })
    results_df = pd.DataFrame(rows)
    results_df.to_csv(os.path.join(OUT_DIR, "binary_auc_results_v3.csv"), index=False)
    print(f"       Saved binary_auc_results_v3.csv")

    # 2. Best hyperparams (first repeat)
    param_summary = {name: plist[0] for name, plist in all_best_params.items() if plist}
    with open(os.path.join(OUT_DIR, "best_hyperparams_v3.json"), "w") as f:
        json.dump(param_summary, f, indent=2, default=str)
    print(f"       Saved best_hyperparams_v3.json")

    # 3. Comparison: v3 vs Phase 2
    comparison_rows = []
    for _, row in results_df.iterrows():
        comparison_rows.append({
            "pipeline": "v3_StarDist", "model": row["model"],
            "mean_AUC": row["mean_AUC"],
            "CI_2.5":   row["CI_2.5"],
            "CI_97.5":  row["CI_97.5"],
        })
    if os.path.exists(PHASE2_BINARY):
        p2 = pd.read_csv(PHASE2_BINARY)
        for _, row in p2.iterrows():
            comparison_rows.append({
                "pipeline": "v2_Cellpose", "model": row["model"],
                "mean_AUC": row["mean_AUC"],
                "CI_2.5":   row["CI_2.5"],
                "CI_97.5":  row["CI_97.5"],
            })
    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(OUT_DIR, "comparison_v2_vs_v3.csv"), index=False)
    print(f"       Saved comparison_v2_vs_v3.csv")

    return results_df


def plot_roc(roc_data, results_df):
    fig, ax = plt.subplots(figsize=(9, 8))

    colors = {
        "RF_tuned":  "#2ecc71",
        "XGB_tuned": "#3498db",
        "LGB_tuned": "#e67e22",
        "SVM_tuned": "#9b59b6",
        "Stacking":  "#e74c3c",
    }

    for name in ["RF_tuned", "XGB_tuned", "LGB_tuned", "SVM_tuned", "Stacking"]:
        if not roc_data[name]["y_true"]:
            continue
        y_true = np.array(roc_data[name]["y_true"])
        y_prob = np.array(roc_data[name]["y_prob"])
        fpr, tpr, _ = roc_curve(y_true, y_prob)

        row    = results_df[results_df["model"] == name]
        cv_auc = row["mean_AUC"].values[0] if len(row) > 0 else auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (CV AUC={cv_auc:.4f})",
                linewidth=2.5, color=colors.get(name, "#333333"))

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("v3 (StarDist) — Binary ROC\n"
                 "(LASSO-selected features, 5-fold 10-repeat CV)", fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "roc_curves_v3.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"       Saved {out_path}")


# ═══════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════
def main():
    print("=" * 70)
    print("v3 GRADE CLASSIFICATION (StarDist resegmentation pipeline)")
    print("=" * 70)
    t_start = time.time()

    print("\n[1/5] Loading data ...")
    slide_df, feature_cols = load_data()

    all_feat_cols = [c for c in feature_cols if c != "slide"]
    X = slide_df[all_feat_cols].fillna(0).values
    y = slide_df["binary_grade"].values
    print(f"       X shape: {X.shape}, class balance: {np.bincount(y)}")

    print(f"\n[2/5] Running {N_SPLITS}-fold, {N_REPEATS}-repeat outer CV with Optuna tuning ...")
    print(f"       ({N_OPTUNA_TRIALS} Optuna trials per model, {N_INNER_SPLITS}-fold inner CV)")
    print(f"       Models: RF, XGBoost, LightGBM, SVM-RBF + Stacking\n")

    model_aucs, all_best_params, avg_n_selected, roc_data = evaluate_outer_cv(X, y)

    print("\n[3/5] Results:")
    print(f"       Avg LASSO-selected features: {avg_n_selected:.1f}")
    for name, aucs in model_aucs.items():
        if not aucs:
            continue
        arr = np.array(aucs)
        print(f"       {name:15s}:  AUC = {arr.mean():.4f}  "
              f"[{np.percentile(arr, 2.5):.4f}, {np.percentile(arr, 97.5):.4f}]  "
              f"(std={arr.std():.4f})")

    print("\n[4/5] Saving outputs ...")
    results_df = save_results(model_aucs, all_best_params, avg_n_selected, roc_data)

    print("\n[5/5] Plotting ROC curves ...")
    plot_roc(roc_data, results_df)

    elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print("v3 SUMMARY")
    print("=" * 70)

    best_row = results_df.loc[results_df["mean_AUC"].idxmax()]
    print(f"\n  BEST (v3): {best_row['model']} = AUC {best_row['mean_AUC']:.4f} "
          f"[{best_row['CI_2.5']:.4f}, {best_row['CI_97.5']:.4f}]")

    if os.path.exists(PHASE2_BINARY):
        p2     = pd.read_csv(PHASE2_BINARY)
        p2_best = p2.loc[p2["mean_AUC"].idxmax()]
        print(f"  BEST (v2): {p2_best['model']} = AUC {p2_best['mean_AUC']:.4f}")
        delta = best_row["mean_AUC"] - p2_best["mean_AUC"]
        sign  = "+" if delta >= 0 else ""
        print(f"  v3 vs v2:  {sign}{delta:.4f}  "
              f"({'improvement' if delta > 0 else 'regression'})")

    if best_row["mean_AUC"] >= 0.80:
        print("\n  TARGET REACHED: AUC >= 0.80!")
    else:
        gap = 0.80 - best_row["mean_AUC"]
        print(f"\n  Gap to target: {gap:.4f}")

    print(f"\n  Total runtime: {elapsed/60:.1f} minutes")
    print(f"  All outputs saved to {OUT_DIR}/")
    print("[DONE]")


if __name__ == "__main__":
    main()
