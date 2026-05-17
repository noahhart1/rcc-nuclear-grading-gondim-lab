#!/usr/bin/env python3
"""
grade_auc_baseline.py — Run the same AUC evaluation as grade_auc.py but on the
OLD consolidated_519_with_clusters.csv (original features, no v2 additions).

This provides a direct baseline comparison to see if the 12 new v2 features
(convexity, compactness, GLCM texture, nucleolus, density) improve grade
prediction over the original feature set.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════
PROJECT = "/mnt/lab/digitalpathology/noah_kidney_nuclei"
RESULTS = os.path.join(PROJECT, "results")
INPUT_CSV = os.path.join(RESULTS, "consolidated_519_with_clusters.csv")  # OLD data
CLINICAL_TSV = os.path.join(PROJECT, "clinical.tsv")
OUT_DIR = os.path.join(RESULTS, "grade_auc_baseline")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10

# Morphology features — same list as grade_auc.py (only columns present will be used)
MORPH_COLS = [
    "area", "perimeter", "equivalent_diameter", "eccentricity", "solidity",
    "extent", "major_axis", "minor_axis", "circularity",
    "mean_gray", "median_gray", "std_gray",
    "mean_hematoxylin_OD", "std_hematoxylin_OD",
    "mean_R", "mean_G", "mean_B",
]

# Also try the _px suffixed names in case they don't match
MORPH_COLS_PX = [
    "area_px", "perimeter_px", "equivalent_diameter_px", "eccentricity", "solidity",
    "extent", "major_axis_px", "minor_axis_px", "circularity",
    "mean_gray", "median_gray", "std_gray",
    "mean_hematoxylin_OD", "std_hematoxylin_OD",
    "mean_R", "mean_G", "mean_B",
]


def extract_case_id(slide_name):
    """TCGA-XX-XXXX-... -> TCGA-XX-XXXX"""
    parts = slide_name.split("-")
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


def compute_slide_features(df, morph_cols):
    """Compute slide-level cluster proportions and mean morphology features."""
    ct = pd.crosstab(df["slide"], df["cluster"], normalize="index")
    ct.columns = [f"cluster_{c}_prop" for c in ct.columns]

    available_morph = [c for c in morph_cols if c in df.columns]
    if available_morph:
        morph_means = df.groupby("slide")[available_morph].mean()
        morph_means.columns = [f"{c}_mean" for c in morph_means.columns]
        slide_df = ct.join(morph_means, how="left")
    else:
        slide_df = ct

    return slide_df


def run_cv(X, y, model_name, model, n_splits, n_repeats, random_state):
    """Run repeated stratified CV and return AUC scores."""
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    aucs = []
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", model),
        ])
        pipe.fit(X_train, y_train)

        if hasattr(pipe, "predict_proba"):
            y_prob = pipe.predict_proba(X_test)
            if y_prob.shape[1] == 2:
                auc_val = roc_auc_score(y_test, y_prob[:, 1])
            else:
                auc_val = roc_auc_score(
                    y_test, y_prob, multi_class="ovr", average="macro"
                )
        else:
            y_prob = pipe.decision_function(X_test)
            auc_val = roc_auc_score(y_test, y_prob)

        aucs.append(auc_val)

    return np.array(aucs)


def plot_roc_binary(X, y, feature_label, out_path):
    """Train on full data and plot ROC curve for binary classification."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=RANDOM_STATE)
    all_y, all_prob = [], []
    for train_idx, test_idx in cv.split(X, y):
        pipe.fit(X[train_idx], y[train_idx])
        all_y.extend(y[test_idx])
        all_prob.extend(pipe.predict_proba(X[test_idx])[:, 1])

    fpr, tpr, _ = roc_curve(all_y, all_prob)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc


def main():
    print("=" * 60)
    print("BASELINE AUC — Old features (consolidated_519_with_clusters)")
    print("=" * 60)

    # ─── Load grades ───
    print("\n[1/6] Loading clinical grade data ...")
    grade_map = load_grade_map(CLINICAL_TSV)
    print(f"       {len(grade_map)} cases with valid grades")

    # ─── Load nuclei data ───
    print(f"[2/6] Loading {os.path.basename(INPUT_CSV)} ...")
    all_cols = pd.read_csv(INPUT_CSV, nrows=0).columns.tolist()
    print(f"       Available columns: {all_cols}")

    # Resolve morphology columns (handle _px suffix)
    morph_cols_resolved = []
    for c in MORPH_COLS_PX:
        if c in all_cols:
            morph_cols_resolved.append(c)
    print(f"       Using {len(morph_cols_resolved)} morphology columns: {morph_cols_resolved}")

    use_cols = ["slide", "cluster"] + morph_cols_resolved
    use_cols = [c for c in use_cols if c in all_cols]
    df = pd.read_csv(INPUT_CSV, usecols=use_cols)
    print(f"       {len(df):,} nuclei, {df['slide'].nunique()} slides")

    # ─── Map grades ───
    print("[3/6] Mapping slides to grades ...")
    df["case_id"] = df["slide"].apply(extract_case_id)
    df["grade"] = df["case_id"].map(grade_map)
    df = df[df["grade"].notna()].copy()
    print(f"       {df['slide'].nunique()} graded slides, {len(df):,} nuclei")

    # ─── Build slide-level features ───
    print("[4/6] Computing slide-level features ...")
    slide_df = compute_slide_features(df, morph_cols_resolved)

    slide_grade = df[["slide", "grade"]].drop_duplicates().set_index("slide")
    slide_df = slide_df.join(slide_grade, how="inner")
    print(f"       {len(slide_df)} slides with features + grade")

    grade_counts = slide_df["grade"].value_counts().sort_index()
    for g, n in grade_counts.items():
        print(f"         {g}: {n} slides")

    # ─── Feature sets ───
    cluster_cols = [c for c in slide_df.columns if c.startswith("cluster_")]
    morph_mean_cols = [c for c in slide_df.columns if c.endswith("_mean")]

    feature_sets = {
        "cluster_props": cluster_cols,
        "morphology": morph_mean_cols,
        "combined": cluster_cols + morph_mean_cols,
    }

    models = {
        "LogReg": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RF": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=RANDOM_STATE
        ),
    }

    # ─── Binary: Low (G1/G2) vs High (G3/G4) ───
    print("\n[5/6] Binary classification: Low-grade (G1/G2) vs High-grade (G3/G4) ...")
    slide_df["binary_grade"] = slide_df["grade"].map(
        {"G1": 0, "G2": 0, "G3": 1, "G4": 1}
    )

    binary_results = []
    for feat_name, feat_cols in feature_sets.items():
        X = slide_df[feat_cols].fillna(0).values
        y = slide_df["binary_grade"].values
        for model_name, model in models.items():
            aucs = run_cv(X, y, model_name, model, N_SPLITS, N_REPEATS, RANDOM_STATE)
            mean_auc = aucs.mean()
            ci_lo = np.percentile(aucs, 2.5)
            ci_hi = np.percentile(aucs, 97.5)
            binary_results.append({
                "features": feat_name,
                "model": model_name,
                "mean_AUC": round(mean_auc, 4),
                "CI_2.5": round(ci_lo, 4),
                "CI_97.5": round(ci_hi, 4),
                "n_folds": len(aucs),
            })
            print(f"       {feat_name:16s} + {model_name:6s}:  AUC = {mean_auc:.4f}  "
                  f"[{ci_lo:.4f}, {ci_hi:.4f}]")

    binary_df = pd.DataFrame(binary_results)
    binary_df.to_csv(os.path.join(OUT_DIR, "binary_auc_results.csv"), index=False)

    # ─── Multiclass: G1 vs G2 vs G3 vs G4 (OVR) ───
    print("\n       Multiclass (G1-G4, one-vs-rest) ...")
    grade_to_int = {"G1": 0, "G2": 1, "G3": 2, "G4": 3}
    slide_df["grade_int"] = slide_df["grade"].map(grade_to_int)

    multi_results = []
    for feat_name, feat_cols in feature_sets.items():
        X = slide_df[feat_cols].fillna(0).values
        y = slide_df["grade_int"].values
        for model_name, model in models.items():
            aucs = run_cv(X, y, model_name, model, N_SPLITS, N_REPEATS, RANDOM_STATE)
            mean_auc = aucs.mean()
            ci_lo = np.percentile(aucs, 2.5)
            ci_hi = np.percentile(aucs, 97.5)
            multi_results.append({
                "features": feat_name,
                "model": model_name,
                "mean_AUC_OVR": round(mean_auc, 4),
                "CI_2.5": round(ci_lo, 4),
                "CI_97.5": round(ci_hi, 4),
                "n_folds": len(aucs),
            })
            print(f"       {feat_name:16s} + {model_name:6s}:  AUC = {mean_auc:.4f}  "
                  f"[{ci_lo:.4f}, {ci_hi:.4f}]")

    multi_df = pd.DataFrame(multi_results)
    multi_df.to_csv(os.path.join(OUT_DIR, "multiclass_auc_results.csv"), index=False)

    # ─── ROC curves (binary, logistic regression) ───
    print("\n[6/6] Generating ROC curve plots ...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Binary ROC
    ax = axes[0]
    y_bin = slide_df["binary_grade"].values
    for feat_name, feat_cols in feature_sets.items():
        X = slide_df[feat_cols].fillna(0).values
        fpr, tpr, roc_auc = plot_roc_binary(X, y_bin, feat_name, None)
        ax.plot(fpr, tpr, label=f"{feat_name} (AUC={roc_auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("BASELINE: Binary Low vs High grade\n(LogReg, 5-fold CV, old features)", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    # Multiclass ROC (OVR per grade, combined features)
    ax = axes[1]
    X_comb = slide_df[feature_sets["combined"]].fillna(0).values
    y_multi = slide_df["grade_int"].values
    grade_labels = ["G1", "G2", "G3", "G4"]

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=RANDOM_STATE)
    all_y, all_prob = [], []
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    for train_idx, test_idx in cv.split(X_comb, y_multi):
        pipe.fit(X_comb[train_idx], y_multi[train_idx])
        all_y.extend(y_multi[test_idx])
        all_prob.extend(pipe.predict_proba(X_comb[test_idx]).tolist())

    all_y = np.array(all_y)
    all_prob = np.array(all_prob)
    y_bin_all = label_binarize(all_y, classes=[0, 1, 2, 3])

    colors = ["#2ecc71", "#3498db", "#e67e22", "#e74c3c"]
    for i, (grade_label, color) in enumerate(zip(grade_labels, colors)):
        fpr_i, tpr_i, _ = roc_curve(y_bin_all[:, i], all_prob[:, i])
        auc_i = auc(fpr_i, tpr_i)
        ax.plot(fpr_i, tpr_i, label=f"{grade_label} (AUC={auc_i:.3f})",
                linewidth=2, color=color)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("BASELINE: Multiclass OVR Per-grade ROC\n(LogReg, combined, 5-fold CV, old features)", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "roc_curves_baseline.png")
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"       Saved {fig_path}")

    # ─── Print comparison summary ───
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  Baseline results saved to: {OUT_DIR}/")
    print(f"  V2 results are in:         {RESULTS}/grade_auc/")
    print("\n  Compare binary_auc_results.csv from each directory")
    print("  to see if v2 features improved grade prediction.")
    print("=" * 60)
    print("[DONE]")


if __name__ == "__main__":
    main()
