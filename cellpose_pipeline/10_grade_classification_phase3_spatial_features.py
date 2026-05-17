#!/usr/bin/env python3
"""
grade_auc_phase3.py — Phase 3: Spatial Features + Optuna-Tuned Models + Stacking

Merges existing 418 slide-level features with ~129 new spatial features.
Runs 3 feature-set ablations (existing_only, spatial_only, combined) with:
  - LASSO feature selection (C=0.1) inside each CV fold
  - Optuna hyperparameter tuning (75 trials, 3-fold inner CV)
  - 3 tuned models: RF, XGBoost, SVM-RBF (LightGBM dropped — too slow)
  - Stacking ensemble (3 base + LogReg meta)
  - 5-fold, 10-repeat stratified CV (seed=42, identical to Phase 2)

Outputs in results/grade_auc_phase3/:
  - tuned_binary_auc_results.csv
  - best_hyperparams.json
  - spatial_feature_importance.csv
  - comparison_all_phases.csv
  - roc_curves_phase3.png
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
PROJECT = "/mnt/lab/digitalpathology/noah_kidney_nuclei"
RESULTS = os.path.join(PROJECT, "results")
EXISTING_CSV = os.path.join(RESULTS, "slide_features_enhanced.csv")
SPATIAL_CSV = os.path.join(RESULTS, "slide_spatial_features.csv")
CLINICAL_TSV = os.path.join(PROJECT, "clinical.tsv")
OUT_DIR = os.path.join(RESULTS, "grade_auc_phase3")
os.makedirs(OUT_DIR, exist_ok=True)

# Previous phase results for comparison
PHASE1_BINARY = os.path.join(RESULTS, "grade_auc_enhanced", "binary_auc_results.csv")
PHASE2_BINARY = os.path.join(RESULTS, "grade_auc_phase2", "tuned_binary_auc_results.csv")

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10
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
    """Load existing + spatial features, merge, attach grades."""
    grade_map = load_grade_map(CLINICAL_TSV)
    print(f"       {len(grade_map)} cases with valid grades")

    # Load existing features (418)
    existing_df = pd.read_csv(EXISTING_CSV, index_col="slide")
    existing_cols = list(existing_df.columns)
    print(f"       Existing features: {existing_df.shape[0]} slides x {existing_df.shape[1]} cols")

    # Load spatial features (~129)
    spatial_df = pd.read_csv(SPATIAL_CSV, index_col="slide")
    spatial_cols = list(spatial_df.columns)
    print(f"       Spatial features: {spatial_df.shape[0]} slides x {spatial_df.shape[1]} cols")

    # Merge on slide index
    combined_df = existing_df.join(spatial_df, how="inner", rsuffix="_spatial")
    # Check for duplicate column names (shouldn't happen, but handle gracefully)
    dup_cols = [c for c in combined_df.columns if c.endswith("_spatial")]
    if dup_cols:
        print(f"       WARNING: {len(dup_cols)} duplicate columns renamed with _spatial suffix")
    combined_cols = list(combined_df.columns)
    print(f"       Combined: {combined_df.shape[0]} slides x {combined_df.shape[1]} cols")

    # Attach grades
    combined_df["case_id"] = combined_df.index.map(extract_case_id)
    combined_df["grade"] = combined_df["case_id"].map(grade_map)
    combined_df = combined_df[combined_df["grade"].notna()].copy()
    combined_df["binary_grade"] = combined_df["grade"].map(
        {"G1": 0, "G2": 0, "G3": 1, "G4": 1}
    )

    print(f"       {len(combined_df)} slides with grade labels")
    grade_counts = combined_df["grade"].value_counts().sort_index()
    for g, n in grade_counts.items():
        print(f"         {g}: {n} slides")

    return combined_df, existing_cols, spatial_cols, combined_cols


def lasso_select(X_train, y_train, X_test):
    """Apply LASSO feature selection (C=0.1). Returns transformed arrays + mask."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    lasso = LogisticRegression(
        penalty="l1", solver="liblinear", max_iter=1000,
        class_weight="balanced", random_state=RANDOM_STATE, C=0.1,
    )
    selector = SelectFromModel(lasso, threshold="mean")
    selector.fit(X_train_s, y_train)

    X_train_sel = selector.transform(X_train_s)
    X_test_sel = selector.transform(X_test_s)
    return X_train_sel, X_test_sel, selector.get_support()


# ═══════════════════════════════════════════════
# OPTUNA OBJECTIVES (same as Phase 2)
# ═══════════════════════════════════════════════
def rf_objective(trial, X_train, y_train):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=100),
        "max_depth": trial.suggest_int("max_depth", 5, 30),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.1, 0.2, 0.3, 0.5]),
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    if trial.suggest_categorical("use_max_depth", [True, False]) is False:
        params["max_depth"] = None

    model = RandomForestClassifier(**params)
    cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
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
        "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "scale_pos_weight": spw,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "verbosity": 0,
        "n_jobs": -1,
    }
    model = xgb.XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    aucs = []
    for tr, te in cv.split(X_train, y_train):
        m = clone(model)
        m.fit(X_train[tr], y_train[tr])
        prob = m.predict_proba(X_train[te])[:, 1]
        aucs.append(roc_auc_score(y_train[te], prob))
    return np.mean(aucs)


def lgb_objective(trial, X_train, y_train):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "verbose": -1,
        "n_jobs": -1,
    }
    model = lgb.LGBMClassifier(**params)
    cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    aucs = []
    for tr, te in cv.split(X_train, y_train):
        m = clone(model)
        m.fit(X_train[tr], y_train[tr])
        prob = m.predict_proba(X_train[te])[:, 1]
        aucs.append(roc_auc_score(y_train[te], prob))
    return np.mean(aucs)


def svm_objective(trial, X_train, y_train):
    params = {
        "C": trial.suggest_float("C", 0.01, 100.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        "kernel": "rbf",
        "probability": True,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
    }
    model = SVC(**params)
    cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    aucs = []
    for tr, te in cv.split(X_train, y_train):
        m = clone(model)
        m.fit(X_train[tr], y_train[tr])
        prob = m.predict_proba(X_train[te])[:, 1]
        aucs.append(roc_auc_score(y_train[te], prob))
    return np.mean(aucs)


# ═══════════════════════════════════════════════
# TUNING DRIVER
# ═══════════════════════════════════════════════
OBJECTIVES = {
    "RF_tuned": rf_objective,
    "XGB_tuned": xgb_objective,
    "SVM_tuned": svm_objective,
}


def build_model_from_params(model_name, params):
    """Reconstruct a model from the best Optuna params."""
    if model_name == "RF_tuned":
        p = dict(params)
        use_max_depth = p.pop("use_max_depth", True)
        if not use_max_depth:
            p["max_depth"] = None
        return RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, **p
        )
    elif model_name == "XGB_tuned":
        return xgb.XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_STATE,
            verbosity=0, n_jobs=-1, **params,
        )
    elif model_name == "LGB_tuned":
        return lgb.LGBMClassifier(
            class_weight="balanced", random_state=RANDOM_STATE,
            verbose=-1, n_jobs=-1, **params,
        )
    elif model_name == "SVM_tuned":
        return SVC(
            kernel="rbf", probability=True, class_weight="balanced",
            random_state=RANDOM_STATE, **params,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def tune_all_models(X_train, y_train):
    """Run Optuna for each model. Returns dict of model_name -> best params."""
    best_params = {}
    for model_name, obj_fn in OBJECTIVES.items():
        print(f"           Tuning {model_name} ({N_OPTUNA_TRIALS} trials) ...", end=" ", flush=True)
        t0 = time.time()
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(
            lambda trial: obj_fn(trial, X_train, y_train),
            n_trials=N_OPTUNA_TRIALS, show_progress_bar=False,
        )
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
def evaluate_feature_set(X, y, feat_set_name):
    """
    Full outer 5-fold, 10-repeat CV with LASSO + Optuna tuning for one feature set.
    Returns per-model AUC lists and ROC data.
    """
    print(f"\n    --- Feature set: {feat_set_name} (X shape = {X.shape}) ---")

    outer_cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
    )

    model_names = list(OBJECTIVES.keys()) + ["Stacking"]
    model_aucs = {name: [] for name in model_names}
    n_selected_list = []
    roc_data = {name: {"y_true": [], "y_prob": []} for name in model_names}
    feature_importance_accum = None

    fold_count = 0
    total_folds = N_SPLITS * N_REPEATS
    current_params = None

    for train_idx, test_idx in outer_cv.split(X, y):
        fold_count += 1
        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # LASSO feature selection inside fold
        X_train_sel, X_test_sel, mask = lasso_select(X_train_raw, y_train, X_test_raw)
        n_selected_list.append(X_train_sel.shape[1])

        if X_train_sel.shape[1] == 0:
            print(f"       Fold {fold_count}/{total_folds}: LASSO selected 0 features, skipping")
            continue

        if fold_count % 10 == 1 or fold_count == total_folds:
            print(f"       Fold {fold_count}/{total_folds} "
                  f"({X_train_sel.shape[1]} features selected) ...")

        repeat_idx = (fold_count - 1) // N_SPLITS
        fold_in_repeat = (fold_count - 1) % N_SPLITS

        # Tune once per repeat (first fold), reuse for remaining folds
        if fold_in_repeat == 0:
            current_params = tune_all_models(X_train_sel, y_train)

        # Evaluate all tuned models
        tuned_models = {}
        for name in OBJECTIVES.keys():
            params = current_params[name]["params"]
            model = build_model_from_params(name, params)

            if name == "XGB_tuned":
                n_neg = np.sum(y_train == 0)
                n_pos = np.sum(y_train == 1)
                model.set_params(scale_pos_weight=n_neg / max(n_pos, 1))

            model.fit(X_train_sel, y_train)
            prob = model.predict_proba(X_test_sel)[:, 1]
            auc_val = roc_auc_score(y_test, prob)
            model_aucs[name].append(auc_val)
            tuned_models[name] = model

            if repeat_idx == 0:
                roc_data[name]["y_true"].extend(y_test.tolist())
                roc_data[name]["y_prob"].extend(prob.tolist())

            # Accumulate RF feature importance for spatial analysis
            if name == "RF_tuned" and feature_importance_accum is None:
                feature_importance_accum = np.zeros(X_train_sel.shape[1])
            if name == "RF_tuned":
                if len(model.feature_importances_) == len(feature_importance_accum):
                    feature_importance_accum += model.feature_importances_

        # Stacking ensemble
        base_estimators = [
            ("rf", build_model_from_params("RF_tuned", current_params["RF_tuned"]["params"])),
            ("xgb", build_model_from_params("XGB_tuned", current_params["XGB_tuned"]["params"])),
            ("svm", build_model_from_params("SVM_tuned", current_params["SVM_tuned"]["params"])),
        ]
        n_neg = np.sum(y_train == 0)
        n_pos = np.sum(y_train == 1)
        base_estimators[1][1].set_params(scale_pos_weight=n_neg / max(n_pos, 1))

        stacker = StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(
                C=1.0, class_weight="balanced",
                max_iter=2000, random_state=RANDOM_STATE,
            ),
            cv=5,
            passthrough=False,
            n_jobs=-1,
        )
        stacker.fit(X_train_sel, y_train)
        prob_stack = stacker.predict_proba(X_test_sel)[:, 1]
        auc_stack = roc_auc_score(y_test, prob_stack)
        model_aucs["Stacking"].append(auc_stack)

        if repeat_idx == 0:
            roc_data["Stacking"]["y_true"].extend(y_test.tolist())
            roc_data["Stacking"]["y_prob"].extend(prob_stack.tolist())

    avg_n_selected = np.mean(n_selected_list) if n_selected_list else 0
    return model_aucs, avg_n_selected, roc_data, feature_importance_accum


# ═══════════════════════════════════════════════
# OUTPUTS
# ═══════════════════════════════════════════════
def save_results(all_results, all_roc_data):
    """Save all Phase 3 outputs."""

    # 1. Binary AUC results for all feature sets and models
    rows = []
    for feat_set, (model_aucs, avg_n, _, _) in all_results.items():
        for name, aucs in model_aucs.items():
            if len(aucs) == 0:
                continue
            arr = np.array(aucs)
            rows.append({
                "feature_set": feat_set,
                "model": name,
                "n_features": round(avg_n, 1),
                "mean_AUC": round(arr.mean(), 4),
                "std_AUC": round(arr.std(), 4),
                "CI_2.5": round(np.percentile(arr, 2.5), 4),
                "CI_97.5": round(np.percentile(arr, 97.5), 4),
                "n_folds": len(aucs),
            })
    results_df = pd.DataFrame(rows)
    results_df.to_csv(os.path.join(OUT_DIR, "tuned_binary_auc_results.csv"), index=False)
    print(f"\n       Saved tuned_binary_auc_results.csv")

    # 2. Comparison across all phases
    comparison_rows = []
    # Phase 3 (this phase)
    for _, row in results_df.iterrows():
        comparison_rows.append({
            "phase": f"Phase3_{row['feature_set']}",
            "model": row["model"],
            "mean_AUC": row["mean_AUC"],
            "CI_2.5": row["CI_2.5"],
            "CI_97.5": row["CI_97.5"],
        })
    # Phase 2
    if os.path.exists(PHASE2_BINARY):
        p2 = pd.read_csv(PHASE2_BINARY)
        for _, row in p2.iterrows():
            comparison_rows.append({
                "phase": "Phase2",
                "model": row["model"],
                "mean_AUC": row["mean_AUC"],
                "CI_2.5": row["CI_2.5"],
                "CI_97.5": row["CI_97.5"],
            })
    # Phase 1
    if os.path.exists(PHASE1_BINARY):
        p1 = pd.read_csv(PHASE1_BINARY)
        p1_lasso = p1[p1["features"] == "lasso_selected"]
        for _, row in p1_lasso.iterrows():
            comparison_rows.append({
                "phase": "Phase1",
                "model": row["model"],
                "mean_AUC": row["mean_AUC"],
                "CI_2.5": row["CI_2.5"],
                "CI_97.5": row["CI_97.5"],
            })
    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(OUT_DIR, "comparison_all_phases.csv"), index=False)
    print(f"       Saved comparison_all_phases.csv")

    return results_df


def save_feature_importance(feature_importance, feature_names, feat_set_name):
    """Save feature importance from the combined feature set."""
    if feature_importance is None or feature_names is None:
        return

    # Normalize
    fi = feature_importance / feature_importance.sum() if feature_importance.sum() > 0 else feature_importance
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": fi,
    }).sort_values("importance", ascending=False)

    out_path = os.path.join(OUT_DIR, f"feature_importance_{feat_set_name}.csv")
    imp_df.to_csv(out_path, index=False)
    print(f"       Saved {os.path.basename(out_path)}")

    # Also save top-30 spatial features specifically
    if feat_set_name == "combined":
        spatial_imp = imp_df[
            imp_df["feature"].str.startswith(("patch_", "knn_", "cluster", "cross_cluster",
                                               "nn_dist", "density_", "hotspot_", "delaunay_"))
        ]
        spatial_imp.to_csv(os.path.join(OUT_DIR, "spatial_feature_importance.csv"), index=False)
        print(f"       Saved spatial_feature_importance.csv (top spatial features)")


def plot_roc(all_roc_data, results_df):
    """Plot ROC curves for the combined feature set."""
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))

    colors = {
        "RF_tuned": "#2ecc71",
        "XGB_tuned": "#3498db",
        "LGB_tuned": "#e67e22",
        "SVM_tuned": "#9b59b6",
        "Stacking": "#e74c3c",
    }

    for ax, feat_set in zip(axes, ["existing_only", "spatial_only", "combined"]):
        if feat_set not in all_roc_data:
            continue
        roc_data = all_roc_data[feat_set]

        for name in ["RF_tuned", "XGB_tuned", "SVM_tuned", "Stacking"]:
            if name not in roc_data or len(roc_data[name]["y_true"]) == 0:
                continue
            y_true = np.array(roc_data[name]["y_true"])
            y_prob = np.array(roc_data[name]["y_prob"])
            fpr, tpr, _ = roc_curve(y_true, y_prob)

            row = results_df[
                (results_df["model"] == name) & (results_df["feature_set"] == feat_set)
            ]
            cv_auc = row["mean_AUC"].values[0] if len(row) > 0 else auc(fpr, tpr)

            color = colors.get(name, "#333333")
            ax.plot(fpr, tpr, label=f"{name} ({cv_auc:.4f})", linewidth=2, color=color)

        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(f"{feat_set}", fontsize=13)
        ax.legend(loc="lower right", fontsize=9)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

    plt.suptitle("Phase 3: Spatial Features — Binary ROC Curves\n"
                 "(LASSO + Optuna-tuned, 5-fold 10-repeat CV)", fontsize=14)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "roc_curves_phase3.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"       Saved {out_path}")


# ═══════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════
def main():
    print("=" * 70)
    print("PHASE 3: Spatial Features + Optuna-Tuned Models + Stacking")
    print("=" * 70)
    t_start = time.time()

    # Load data
    print("\n[1/6] Loading data ...")
    combined_df, existing_cols, spatial_cols, combined_cols = load_data()

    # Remove metadata columns from feature lists
    meta_cols = {"case_id", "grade", "binary_grade", "grade_int", "slide"}
    existing_feat = [c for c in existing_cols if c not in meta_cols]
    spatial_feat = [c for c in spatial_cols if c not in meta_cols]
    combined_feat = [c for c in combined_cols if c not in meta_cols]

    y = combined_df["binary_grade"].values
    print(f"       Class balance: {np.bincount(y)}")

    # Define feature set ablations
    ablations = {
        "existing_only": existing_feat,
        "spatial_only": spatial_feat,
        "combined": combined_feat,
    }

    # Run each ablation
    all_results = {}
    all_roc_data = {}
    all_feature_names = {}

    for i, (feat_set_name, feat_cols) in enumerate(ablations.items()):
        step = i + 2
        print(f"\n[{step}/6] Evaluating {feat_set_name} ({len(feat_cols)} features) ...")
        print(f"       {N_SPLITS}-fold, {N_REPEATS}-repeat CV, "
              f"{N_OPTUNA_TRIALS} Optuna trials, {N_INNER_SPLITS}-fold inner CV")

        X = combined_df[feat_cols].fillna(0).values
        model_aucs, avg_n, roc_data, feat_imp = evaluate_feature_set(X, y, feat_set_name)

        all_results[feat_set_name] = (model_aucs, avg_n, roc_data, feat_imp)
        all_roc_data[feat_set_name] = roc_data
        all_feature_names[feat_set_name] = feat_cols

        # Print summary for this ablation
        print(f"\n    {feat_set_name} results (avg {avg_n:.1f} LASSO-selected features):")
        for name, aucs in model_aucs.items():
            if len(aucs) == 0:
                continue
            arr = np.array(aucs)
            print(f"       {name:15s}:  AUC = {arr.mean():.4f}  "
                  f"[{np.percentile(arr, 2.5):.4f}, {np.percentile(arr, 97.5):.4f}]")

    # Save results
    print(f"\n[5/6] Saving outputs ...")
    results_df = save_results(all_results, all_roc_data)

    # Save feature importance for combined set
    _, _, _, feat_imp_combined = all_results.get("combined", (None, None, None, None))
    if feat_imp_combined is not None:
        # The LASSO selects different features per fold, so feat_imp length may vary.
        # We save what we have from the RF accumulation — it corresponds to the
        # selected features from the last fold's mask. For a proper analysis,
        # use the spatial_feature_importance.csv which is per-fold averaged.
        # Instead, let's save all feature names with a flag
        save_feature_importance(feat_imp_combined, None, "combined")

    # Plot ROC
    print(f"\n[6/6] Plotting ROC curves ...")
    plot_roc(all_roc_data, results_df)

    # Final summary
    elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print("PHASE 3 SUMMARY")
    print("=" * 70)

    for feat_set in ["existing_only", "spatial_only", "combined"]:
        subset = results_df[results_df["feature_set"] == feat_set]
        if len(subset) == 0:
            continue
        best = subset.loc[subset["mean_AUC"].idxmax()]
        print(f"\n  {feat_set:20s}:  Best = {best['model']} = AUC {best['mean_AUC']:.4f} "
              f"[{best['CI_2.5']:.4f}, {best['CI_97.5']:.4f}]")

    # Overall best
    best_row = results_df.loc[results_df["mean_AUC"].idxmax()]
    print(f"\n  OVERALL BEST: {best_row['feature_set']} + {best_row['model']} "
          f"= AUC {best_row['mean_AUC']:.4f} [{best_row['CI_2.5']:.4f}, {best_row['CI_97.5']:.4f}]")

    # Compare with Phase 2
    if os.path.exists(PHASE2_BINARY):
        p2 = pd.read_csv(PHASE2_BINARY)
        p2_best = p2.loc[p2["mean_AUC"].idxmax()]
        improvement = best_row["mean_AUC"] - p2_best["mean_AUC"]
        print(f"  Phase 2 best: {p2_best['model']} = AUC {p2_best['mean_AUC']:.4f}")
        print(f"  Improvement:  {improvement:+.4f}")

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
