#!/usr/bin/env python3
"""
grade_auc_enhanced.py — Enhanced RCC grade prediction using enriched slide-level features.

Reads slide_features_enhanced.csv (produced by build_slide_features.py), attaches grades,
and evaluates multiple models x feature-set ablations with LASSO feature selection.

Models:
  1. LogisticRegression (class_weight="balanced")
  2. RandomForest (n=500, class_weight="balanced")
  3. HistGradientBoostingClassifier
  4. XGBoost / LightGBM (if installed)

Feature-set ablations:
  - cluster_props_only (5 features)
  - global_morph_only (~240 distribution stats)
  - nucleolus_derived (8 features)
  - worst_area_pooling (~10 features)
  - all_features (~418 features)
  - lasso_selected (LASSO-selected subset, inside CV)

CV: 5-fold, 10-repeat stratified, class_weight="balanced"

Outputs in results/grade_auc_enhanced/:
  - binary_auc_results.csv
  - multiclass_auc_results.csv
  - feature_importance.csv
  - roc_curves_enhanced.png
  - comparison_summary.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel
import warnings
warnings.filterwarnings("ignore")

# Force unbuffered output so SLURM logs update in real time
sys.stdout.reconfigure(line_buffering=True)

# Try importing gradient boosting libraries
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════
PROJECT = "/mnt/lab/digitalpathology/noah_kidney_nuclei"
RESULTS = os.path.join(PROJECT, "results")
INPUT_CSV = os.path.join(RESULTS, "slide_features_enhanced.csv")
CLINICAL_TSV = os.path.join(PROJECT, "clinical.tsv")
OUT_DIR = os.path.join(RESULTS, "grade_auc_enhanced")
os.makedirs(OUT_DIR, exist_ok=True)

# Also load previous results for comparison
PREV_BINARY = os.path.join(RESULTS, "grade_auc", "binary_auc_results.csv")

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10


def extract_case_id(slide_name):
    """TCGA-XX-XXXX-... -> TCGA-XX-XXXX"""
    parts = str(slide_name).split("-")
    if len(parts) >= 3:
        return "-".join(parts[:3])
    return None


def load_grade_map(clinical_path):
    """Return case_id -> grade dict for G1-G4 only."""
    clin = pd.read_csv(clinical_path, sep="\t", low_memory=False)
    clin = clin[["cases.submitter_id", "diagnoses.tumor_grade"]].copy()
    clin.columns = ["case_id", "grade"]
    valid = clin[clin["grade"].isin(["G1", "G2", "G3", "G4"])].copy()
    grade_map = valid.drop_duplicates(subset="case_id", keep="first")
    return grade_map.set_index("case_id")["grade"].to_dict()


def define_feature_sets(columns):
    """Define the 5 named feature subsets from column names."""
    # Cluster proportions
    cluster_props = [c for c in columns if c.startswith("cluster_") and c.endswith("_prop")]

    # Distribution stats (240): columns like {feature}_{stat} for stat in mean/std/median/p10/p90/skew/kurtosis/iqr
    stat_suffixes = ("_mean", "_std", "_median", "_p10", "_p90", "_skew", "_kurtosis", "_iqr")
    # Exclude per-cluster means (which contain "cluster" in name) and nucleolus-derived
    global_morph = [c for c in columns
                    if any(c.endswith(s) for s in stat_suffixes)
                    and "cluster" not in c
                    and c not in cluster_props]

    # Nucleolus-derived (8)
    nucleolus_derived = [c for c in columns
                         if c.startswith("pct_nucleol") or c.startswith("cond_mean_nucleol")
                         or c.startswith("p90_nucleol") or c.startswith("max_nucleol")
                         or c.startswith("cond_mean_nucleolus") or c.startswith("p90_nucleolus")
                         or c.startswith("max_nucleolus")]

    # Worst-area pooling
    worst_area = [c for c in columns
                  if "top1pct" in c or "top5pct" in c or "bottom1pct" in c or "bottom5pct" in c]

    # All features
    all_features = [c for c in columns if c != "slide"]

    return {
        "cluster_props_only": cluster_props,
        "global_morph_only": global_morph,
        "nucleolus_derived": nucleolus_derived,
        "worst_area_pooling": worst_area,
        "all_features": all_features,
    }


def build_models():
    """Build dict of model_name -> model instance."""
    models = {
        "LogReg": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE, C=1.0
        ),
        "RF": RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=RANDOM_STATE,
            max_depth=None, min_samples_leaf=5
        ),
        "HistGBM": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=5,
            random_state=RANDOM_STATE,
        ),
    }

    if HAS_XGB:
        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            use_label_encoder=False, eval_metric="logloss",
            random_state=RANDOM_STATE, verbosity=0,
        )

    if HAS_LGB:
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            class_weight="balanced", random_state=RANDOM_STATE, verbose=-1,
        )

    return models


def run_cv(X, y, model, n_splits, n_repeats, random_state, use_lasso=False):
    """
    Run repeated stratified CV and return AUC scores.
    If use_lasso=True, apply LASSO feature selection inside each fold.
    """
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    aucs = []
    n_selected_list = []

    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scale
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # Optional LASSO feature selection (inside fold)
        if use_lasso:
            n_classes = len(np.unique(y_train))
            lasso = LogisticRegression(
                penalty="l1", solver="liblinear", max_iter=1000,
                class_weight="balanced", random_state=random_state,
                C=0.1,  # Strong regularization for feature selection
            )
            selector = SelectFromModel(lasso, threshold="mean")
            selector.fit(X_train_s, y_train)
            X_train_s = selector.transform(X_train_s)
            X_test_s = selector.transform(X_test_s)
            n_selected_list.append(X_train_s.shape[1])

            # If LASSO selects 0 features, skip this fold
            if X_train_s.shape[1] == 0:
                continue

        # Fit and predict
        model_clone = _clone_model(model)
        model_clone.fit(X_train_s, y_train)

        if hasattr(model_clone, "predict_proba"):
            y_prob = model_clone.predict_proba(X_test_s)
            if y_prob.shape[1] == 2:
                auc_val = roc_auc_score(y_test, y_prob[:, 1])
            else:
                auc_val = roc_auc_score(
                    y_test, y_prob, multi_class="ovr", average="macro"
                )
        else:
            y_prob = model_clone.decision_function(X_test_s)
            auc_val = roc_auc_score(y_test, y_prob)

        aucs.append(auc_val)

    if use_lasso and n_selected_list:
        avg_selected = np.mean(n_selected_list)
    else:
        avg_selected = X.shape[1]

    return np.array(aucs), avg_selected


def _clone_model(model):
    """Clone a sklearn-compatible model."""
    from sklearn.base import clone
    return clone(model)


def get_lasso_feature_importance(X, y, feature_names):
    """Get feature importance from LASSO on full dataset."""
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    n_classes = len(np.unique(y))
    lasso = LogisticRegression(
        penalty="l1", solver="liblinear", max_iter=1000,
        class_weight="balanced", random_state=RANDOM_STATE,
        C=0.1,
    )
    lasso.fit(X_s, y)

    if lasso.coef_.ndim == 1:
        importance = np.abs(lasso.coef_)
    else:
        importance = np.abs(lasso.coef_).mean(axis=0)

    imp_df = pd.DataFrame({
        "feature": feature_names,
        "lasso_importance": importance,
    }).sort_values("lasso_importance", ascending=False)

    return imp_df


def plot_roc_curves(slide_df, feature_sets, best_model_name, best_model, out_path):
    """Generate ROC curve plot for the best model across feature sets."""
    y_bin = slide_df["binary_grade"].values

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # ─── Binary ROC for each feature set ───
    ax = axes[0]
    for feat_name, feat_cols in feature_sets.items():
        if len(feat_cols) == 0:
            continue
        X = slide_df[feat_cols].fillna(0).values
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=RANDOM_STATE)
        all_y, all_prob = [], []
        for train_idx, test_idx in cv.split(X, y_bin):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X[train_idx])
            X_test = scaler.transform(X[test_idx])
            model = _clone_model(best_model)
            model.fit(X_train, y_bin[train_idx])
            prob = model.predict_proba(X_test)[:, 1]
            all_y.extend(y_bin[test_idx])
            all_prob.extend(prob)

        fpr, tpr, _ = roc_curve(all_y, all_prob)
        roc_auc = auc(fpr, tpr)
        n_feat = len(feat_cols)
        ax.plot(fpr, tpr, label=f"{feat_name} ({n_feat}f, AUC={roc_auc:.3f})", linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"Binary: Low vs High grade\n({best_model_name}, 5-fold CV)", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    # ─── Multiclass ROC (all_features, best model) ───
    ax = axes[1]
    all_feat_cols = feature_sets.get("all_features", [])
    if len(all_feat_cols) > 0:
        X_all = slide_df[all_feat_cols].fillna(0).values
        y_multi = slide_df["grade_int"].values
        grade_labels = ["G1", "G2", "G3", "G4"]

        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=RANDOM_STATE)
        all_y_m, all_prob_m = [], []
        for train_idx, test_idx in cv.split(X_all, y_multi):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_all[train_idx])
            X_test = scaler.transform(X_all[test_idx])
            model = _clone_model(best_model)
            model.fit(X_train, y_multi[train_idx])
            all_y_m.extend(y_multi[test_idx])
            all_prob_m.extend(model.predict_proba(X_test).tolist())

        all_y_m = np.array(all_y_m)
        all_prob_m = np.array(all_prob_m)
        y_bin_all = label_binarize(all_y_m, classes=[0, 1, 2, 3])

        colors = ["#2ecc71", "#3498db", "#e67e22", "#e74c3c"]
        for i, (grade_label, color) in enumerate(zip(grade_labels, colors)):
            fpr_i, tpr_i, _ = roc_curve(y_bin_all[:, i], all_prob_m[:, i])
            auc_i = auc(fpr_i, tpr_i)
            ax.plot(fpr_i, tpr_i, label=f"{grade_label} (AUC={auc_i:.3f})",
                    linewidth=2, color=color)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"Multiclass OVR: Per-grade ROC\n({best_model_name}, all features, 5-fold CV)", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"       Saved {out_path}")


def main():
    print("=" * 70)
    print("ENHANCED RCC GRADE PREDICTION — Feature Selection + Classification")
    print("=" * 70)

    # ─── Load grades ───
    print("\n[1/7] Loading clinical grade data ...")
    grade_map = load_grade_map(CLINICAL_TSV)
    print(f"       {len(grade_map)} cases with valid grades")

    # ─── Load enhanced features ───
    print("[2/7] Loading slide_features_enhanced.csv ...")
    slide_df = pd.read_csv(INPUT_CSV, index_col="slide")
    print(f"       {slide_df.shape[0]} slides x {slide_df.shape[1]} features")

    # ─── Attach grades ───
    print("[3/7] Mapping slides to grades ...")
    slide_df["case_id"] = slide_df.index.map(extract_case_id)
    slide_df["grade"] = slide_df["case_id"].map(grade_map)
    slide_df = slide_df[slide_df["grade"].notna()].copy()
    print(f"       {len(slide_df)} slides with grade labels")

    grade_counts = slide_df["grade"].value_counts().sort_index()
    for g, n in grade_counts.items():
        print(f"         {g}: {n} slides")

    # ─── Set up labels ───
    slide_df["binary_grade"] = slide_df["grade"].map(
        {"G1": 0, "G2": 0, "G3": 1, "G4": 1}
    )
    slide_df["grade_int"] = slide_df["grade"].map(
        {"G1": 0, "G2": 1, "G3": 2, "G4": 3}
    )

    # ─── Define feature sets ───
    feature_cols = [c for c in slide_df.columns if c not in
                    ["case_id", "grade", "binary_grade", "grade_int"]]
    feature_sets = define_feature_sets(feature_cols)

    print("\n       Feature set sizes:")
    for name, cols in feature_sets.items():
        print(f"         {name}: {len(cols)} features")

    # ─── Build models ───
    models = build_models()
    print(f"\n       Models: {list(models.keys())}")
    if HAS_XGB:
        print("       XGBoost available")
    if HAS_LGB:
        print("       LightGBM available")

    # ─── Binary classification ───
    print("\n[4/7] Binary classification: Low-grade (G1/G2) vs High-grade (G3/G4) ...")
    binary_results = []

    for feat_name, feat_cols in feature_sets.items():
        if len(feat_cols) == 0:
            print(f"       SKIP {feat_name} (0 features)")
            continue
        X = slide_df[feat_cols].fillna(0).values
        y = slide_df["binary_grade"].values

        for model_name, model in models.items():
            t0 = time.time()
            aucs, n_sel = run_cv(X, y, model, N_SPLITS, N_REPEATS, RANDOM_STATE)
            elapsed = time.time() - t0
            if len(aucs) == 0:
                continue
            mean_auc = aucs.mean()
            ci_lo = np.percentile(aucs, 2.5)
            ci_hi = np.percentile(aucs, 97.5)
            binary_results.append({
                "features": feat_name,
                "model": model_name,
                "n_features": len(feat_cols),
                "mean_AUC": round(mean_auc, 4),
                "CI_2.5": round(ci_lo, 4),
                "CI_97.5": round(ci_hi, 4),
                "n_folds": len(aucs),
            })
            print(f"       {feat_name:22s} + {model_name:10s}:  AUC = {mean_auc:.4f}  "
                  f"[{ci_lo:.4f}, {ci_hi:.4f}]  ({len(feat_cols)}f, {elapsed:.0f}s)")

    # LASSO-selected runs (all_features + LASSO inside CV)
    print("\n       Running LASSO-selected feature sets ...")
    all_feat_cols = feature_sets["all_features"]
    X_all = slide_df[all_feat_cols].fillna(0).values
    y_bin = slide_df["binary_grade"].values

    for model_name, model in models.items():
        aucs, avg_sel = run_cv(X_all, y_bin, model, N_SPLITS, N_REPEATS, RANDOM_STATE, use_lasso=True)
        if len(aucs) == 0:
            continue
        mean_auc = aucs.mean()
        ci_lo = np.percentile(aucs, 2.5)
        ci_hi = np.percentile(aucs, 97.5)
        binary_results.append({
            "features": "lasso_selected",
            "model": model_name,
            "n_features": round(avg_sel, 1),
            "mean_AUC": round(mean_auc, 4),
            "CI_2.5": round(ci_lo, 4),
            "CI_97.5": round(ci_hi, 4),
            "n_folds": len(aucs),
        })
        print(f"       {'lasso_selected':22s} + {model_name:10s}:  AUC = {mean_auc:.4f}  "
              f"[{ci_lo:.4f}, {ci_hi:.4f}]  (~{avg_sel:.0f}f)")

    binary_df = pd.DataFrame(binary_results)
    binary_df.to_csv(os.path.join(OUT_DIR, "binary_auc_results.csv"), index=False)
    print(f"\n       Saved binary results ({len(binary_results)} rows)")

    # ─── Multiclass classification ───
    print("\n[5/7] Multiclass classification: G1 vs G2 vs G3 vs G4 (OVR) ...")
    multi_results = []
    y_multi = slide_df["grade_int"].values

    for feat_name, feat_cols in feature_sets.items():
        if len(feat_cols) == 0:
            continue
        X = slide_df[feat_cols].fillna(0).values
        for model_name, model in models.items():
            aucs, _ = run_cv(X, y_multi, model, N_SPLITS, N_REPEATS, RANDOM_STATE)
            if len(aucs) == 0:
                continue
            mean_auc = aucs.mean()
            ci_lo = np.percentile(aucs, 2.5)
            ci_hi = np.percentile(aucs, 97.5)
            multi_results.append({
                "features": feat_name,
                "model": model_name,
                "n_features": len(feat_cols),
                "mean_AUC_OVR": round(mean_auc, 4),
                "CI_2.5": round(ci_lo, 4),
                "CI_97.5": round(ci_hi, 4),
                "n_folds": len(aucs),
            })
            print(f"       {feat_name:22s} + {model_name:10s}:  AUC = {mean_auc:.4f}  "
                  f"[{ci_lo:.4f}, {ci_hi:.4f}]")

    multi_df = pd.DataFrame(multi_results)
    multi_df.to_csv(os.path.join(OUT_DIR, "multiclass_auc_results.csv"), index=False)

    # ─── Feature importance ───
    print("\n[6/7] Computing feature importance (LASSO on full data) ...")
    imp_df = get_lasso_feature_importance(X_all, y_bin, all_feat_cols)
    imp_df.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False)
    n_nonzero = (imp_df["lasso_importance"] > 0).sum()
    print(f"       {n_nonzero} features with nonzero LASSO coefficient")
    print("       Top 15 features:")
    for _, row in imp_df.head(15).iterrows():
        print(f"         {row['feature']:45s}  {row['lasso_importance']:.4f}")

    # ─── ROC curves ───
    print("\n[7/7] Generating ROC curve plots ...")
    # Use best model from binary results
    if len(binary_results) > 0:
        best_row = binary_df.loc[binary_df["mean_AUC"].idxmax()]
        best_model_name = best_row["model"]
        best_model = models[best_model_name]
        print(f"       Best binary model: {best_model_name} + {best_row['features']} "
              f"(AUC={best_row['mean_AUC']:.4f})")
    else:
        best_model_name = "LogReg"
        best_model = models["LogReg"]

    plot_roc_curves(
        slide_df, feature_sets, best_model_name, best_model,
        os.path.join(OUT_DIR, "roc_curves_enhanced.png")
    )

    # ─── Comparison summary ───
    print("\n       Building comparison summary ...")
    comparison_rows = []

    # Current enhanced results (best per feature set)
    for feat_name in binary_df["features"].unique():
        subset = binary_df[binary_df["features"] == feat_name]
        best = subset.loc[subset["mean_AUC"].idxmax()]
        comparison_rows.append({
            "source": "enhanced",
            "features": feat_name,
            "best_model": best["model"],
            "mean_AUC": best["mean_AUC"],
            "CI_2.5": best["CI_2.5"],
            "CI_97.5": best["CI_97.5"],
        })

    # Previous v2 results (if available)
    if os.path.exists(PREV_BINARY):
        prev_df = pd.read_csv(PREV_BINARY)
        for _, row in prev_df.iterrows():
            comparison_rows.append({
                "source": "v2_baseline",
                "features": row["features"],
                "best_model": row["model"],
                "mean_AUC": row["mean_AUC"],
                "CI_2.5": row["CI_2.5"],
                "CI_97.5": row["CI_97.5"],
            })

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(OUT_DIR, "comparison_summary.csv"), index=False)

    # ─── Print final summary ───
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"\nBinary AUC (best per feature set):")
    for _, row in comp_df[comp_df["source"] == "enhanced"].iterrows():
        print(f"  {row['features']:22s} + {row['best_model']:10s}:  AUC = {row['mean_AUC']:.4f}  "
              f"[{row['CI_2.5']:.4f}, {row['CI_97.5']:.4f}]")

    if "v2_baseline" in comp_df["source"].values:
        print(f"\nPrevious v2 baseline:")
        for _, row in comp_df[comp_df["source"] == "v2_baseline"].iterrows():
            print(f"  {row['features']:22s} + {row['best_model']:10s}:  AUC = {row['mean_AUC']:.4f}  "
                  f"[{row['CI_2.5']:.4f}, {row['CI_97.5']:.4f}]")

    overall_best = binary_df.loc[binary_df["mean_AUC"].idxmax()]
    print(f"\n  BEST OVERALL: {overall_best['features']} + {overall_best['model']} "
          f"= AUC {overall_best['mean_AUC']:.4f}")
    if overall_best["mean_AUC"] >= 0.80:
        print("  TARGET REACHED: AUC >= 0.80!")
    else:
        gap = 0.80 - overall_best["mean_AUC"]
        print(f"  Gap to target: {gap:.4f} (consider Phase 2 options)")

    print(f"\n  All outputs saved to {OUT_DIR}/")
    print("[DONE]")


if __name__ == "__main__":
    main()
