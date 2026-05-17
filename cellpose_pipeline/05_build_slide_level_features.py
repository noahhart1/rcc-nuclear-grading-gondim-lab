#!/usr/bin/env python3
"""
build_slide_features.py — Enhanced slide-level feature engineering for RCC grade prediction.

Reads consolidated_v2.csv (12.6M nuclei, 41 columns) ONCE and produces a compact
slide_features_enhanced.csv (~510 rows x ~420 columns) with:
  1. Distribution statistics (mean, std, median, p10, p90, skew, kurtosis, IQR) for all 30 features
  2. Per-cluster morphology means (30 features x 5 clusters)
  3. Nucleolus-derived features (8)
  4. Worst-area pooling (top 1%/5%/10% of key features)
  5. Cluster proportions (5)
  6. Heterogeneity / coefficient of variation (5)

Output: results/slide_features_enhanced.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════
PROJECT = "/mnt/lab/digitalpathology/noah_kidney_nuclei"
RESULTS = os.path.join(PROJECT, "results")
INPUT_CSV = os.path.join(RESULTS, "consolidated_v2.csv")
OUTPUT_CSV = os.path.join(RESULTS, "slide_features_enhanced.csv")

# All 30 numeric morphology/feature columns (excluding positional, ID, UMAP, cluster)
NUMERIC_COLS = [
    "area_px", "perimeter_px", "equivalent_diameter_px", "eccentricity",
    "solidity", "extent", "major_axis_px", "minor_axis_px", "orientation_rad",
    "circularity", "mean_gray", "median_gray", "std_gray",
    "mean_hematoxylin_OD", "std_hematoxylin_OD",
    "mean_R", "mean_G", "mean_B",
    "convexity", "compactness",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
    "nucleolus_count", "largest_nucleolus_area_px",
    "nucleolus_to_nucleus_area_ratio", "max_nucleolus_OD",
    "nuclei_per_patch", "nuclear_density",
]

# Key features for worst-area pooling (biologically meaningful for grade)
WORST_AREA_COLS = [
    "area_px", "mean_hematoxylin_OD", "largest_nucleolus_area_px",
    "circularity", "eccentricity",
]

# Features for coefficient of variation (heterogeneity)
CV_COLS = [
    "area_px", "eccentricity", "circularity",
    "mean_hematoxylin_OD", "nucleolus_to_nucleus_area_ratio",
]

# Columns to load from CSV (only what we need)
LOAD_COLS = ["slide", "cluster"] + NUMERIC_COLS


def load_data():
    """Load consolidated_v2.csv with only needed columns."""
    print(f"[1/6] Loading {INPUT_CSV} ...")
    t0 = time.time()

    # Check which columns actually exist
    all_cols = pd.read_csv(INPUT_CSV, nrows=0).columns.tolist()
    use_cols = [c for c in LOAD_COLS if c in all_cols]
    missing = [c for c in LOAD_COLS if c not in all_cols]
    if missing:
        print(f"       WARNING: missing columns: {missing}")

    df = pd.read_csv(INPUT_CSV, usecols=use_cols)
    elapsed = time.time() - t0
    print(f"       Loaded {len(df):,} nuclei, {df['slide'].nunique()} slides in {elapsed:.1f}s")
    print(f"       Columns loaded: {len(use_cols)}")
    return df


def compute_distribution_stats(df):
    """
    For each of the 30 numeric features, compute per-slide:
    mean, std, median, p10, p90, skew, kurtosis, IQR.
    Returns DataFrame: slides x (30 * 8 = 240) columns.
    """
    print("[2/6] Computing distribution statistics (30 features x 8 stats) ...")
    t0 = time.time()

    available = [c for c in NUMERIC_COLS if c in df.columns]

    agg_dict = {}
    for col in available:
        agg_dict[(col, "mean")] = (col, "mean")
        agg_dict[(col, "std")] = (col, "std")
        agg_dict[(col, "median")] = (col, "median")
        agg_dict[(col, "p10")] = (col, lambda x: np.nanpercentile(x, 10))
        agg_dict[(col, "p90")] = (col, lambda x: np.nanpercentile(x, 90))
        agg_dict[(col, "skew")] = (col, lambda x: x.skew())
        agg_dict[(col, "kurtosis")] = (col, lambda x: x.kurtosis())
        agg_dict[(col, "iqr")] = (col, lambda x: np.nanpercentile(x, 75) - np.nanpercentile(x, 25))

    # Build aggregation using named agg to avoid lambda conflicts
    # pandas named agg doesn't support duplicate names well with lambdas,
    # so we compute in a loop per feature
    grouped = df.groupby("slide")
    results = {}

    for col in available:
        g = grouped[col]
        results[f"{col}_mean"] = g.mean()
        results[f"{col}_std"] = g.std()
        results[f"{col}_median"] = g.median()
        results[f"{col}_p10"] = g.quantile(0.10)
        results[f"{col}_p90"] = g.quantile(0.90)
        results[f"{col}_skew"] = g.apply(lambda x: x.skew())
        results[f"{col}_kurtosis"] = g.apply(lambda x: x.kurtosis())
        results[f"{col}_iqr"] = g.apply(
            lambda x: np.nanpercentile(x, 75) - np.nanpercentile(x, 25)
        )

    dist_df = pd.DataFrame(results)
    elapsed = time.time() - t0
    print(f"       {dist_df.shape[1]} distribution features, {elapsed:.1f}s")
    return dist_df


def compute_per_cluster_morphology(df):
    """
    Mean of each of 30 features within each of 5 clusters, per slide.
    Returns DataFrame: slides x (30 * 5 = 150) columns.
    """
    print("[3/6] Computing per-cluster morphology (30 features x 5 clusters) ...")
    t0 = time.time()

    available = [c for c in NUMERIC_COLS if c in df.columns]
    clusters = sorted(df["cluster"].dropna().unique())
    print(f"       Found {len(clusters)} clusters: {clusters}")

    results = {}
    for cluster_id in clusters:
        cluster_data = df[df["cluster"] == cluster_id]
        grouped = cluster_data.groupby("slide")
        for col in available:
            results[f"{col}_cluster{cluster_id}_mean"] = grouped[col].mean()

    clust_df = pd.DataFrame(results)
    elapsed = time.time() - t0
    print(f"       {clust_df.shape[1]} per-cluster features, {elapsed:.1f}s")
    return clust_df


def compute_nucleolus_features(df):
    """
    Nucleolus-derived slide-level features (8):
    - % nucleolus-positive (count > 0)
    - % multi-nucleolus (count > 1)
    - conditional mean nucleolus area (among nucleolus-positive)
    - conditional mean nucleolus ratio (among nucleolus-positive)
    - p90 nucleolus area
    - p90 nucleolus OD
    - slide-max nucleolus area
    - slide-max nucleolus OD
    """
    print("[4/6] Computing nucleolus-derived features (8) ...")
    t0 = time.time()

    nuc_cols = ["nucleolus_count", "largest_nucleolus_area_px",
                "nucleolus_to_nucleus_area_ratio", "max_nucleolus_OD"]
    available = [c for c in nuc_cols if c in df.columns]

    if not available or "nucleolus_count" not in df.columns:
        print("       WARNING: nucleolus columns not found, returning empty")
        return pd.DataFrame(index=df["slide"].unique())

    grouped = df.groupby("slide")
    results = {}

    # % nucleolus-positive (count > 0)
    results["pct_nucleolus_positive"] = grouped["nucleolus_count"].apply(
        lambda x: (x > 0).mean()
    )
    # % multi-nucleolus (count > 1)
    results["pct_multi_nucleolus"] = grouped["nucleolus_count"].apply(
        lambda x: (x > 1).mean()
    )

    # Conditional means (among nucleolus-positive nuclei)
    if "largest_nucleolus_area_px" in df.columns:
        results["cond_mean_nucleolus_area"] = grouped.apply(
            lambda g: g.loc[g["nucleolus_count"] > 0, "largest_nucleolus_area_px"].mean()
            if (g["nucleolus_count"] > 0).any() else 0.0
        )
        results["p90_nucleolus_area"] = grouped["largest_nucleolus_area_px"].quantile(0.90)
        results["max_nucleolus_area"] = grouped["largest_nucleolus_area_px"].max()

    if "nucleolus_to_nucleus_area_ratio" in df.columns:
        results["cond_mean_nucleolus_ratio"] = grouped.apply(
            lambda g: g.loc[g["nucleolus_count"] > 0, "nucleolus_to_nucleus_area_ratio"].mean()
            if (g["nucleolus_count"] > 0).any() else 0.0
        )

    if "max_nucleolus_OD" in df.columns:
        results["p90_nucleolus_OD"] = grouped["max_nucleolus_OD"].quantile(0.90)
        results["max_nucleolus_OD_slide"] = grouped["max_nucleolus_OD"].max()

    nuc_df = pd.DataFrame(results)
    elapsed = time.time() - t0
    print(f"       {nuc_df.shape[1]} nucleolus features, {elapsed:.1f}s")
    return nuc_df


def compute_worst_area_pooling(df):
    """
    Top-k mean pooling for key features (top 1%, 5%, 10%).
    Returns DataFrame: slides x (5 features * 3 percentiles = 15, but plan says ~10).
    We do top-1% and top-5% for all 5 key features = 10 features.
    """
    print("[5/6] Computing worst-area pooling (top-1%/top-5% of 5 key features) ...")
    t0 = time.time()

    available = [c for c in WORST_AREA_COLS if c in df.columns]
    grouped = df.groupby("slide")
    results = {}

    for col in available:
        # For circularity, "worst" means lowest (most irregular), so we flip
        if col == "circularity":
            # Bottom 1% and 5% (most irregular nuclei)
            results[f"{col}_bottom1pct"] = grouped[col].apply(
                lambda x: x.nsmallest(max(1, len(x) // 100)).mean()
            )
            results[f"{col}_bottom5pct"] = grouped[col].apply(
                lambda x: x.nsmallest(max(1, len(x) // 20)).mean()
            )
        else:
            # Top 1% and 5% (largest/most abnormal nuclei)
            results[f"{col}_top1pct"] = grouped[col].apply(
                lambda x: x.nlargest(max(1, len(x) // 100)).mean()
            )
            results[f"{col}_top5pct"] = grouped[col].apply(
                lambda x: x.nlargest(max(1, len(x) // 20)).mean()
            )

    worst_df = pd.DataFrame(results)
    elapsed = time.time() - t0
    print(f"       {worst_df.shape[1]} worst-area features, {elapsed:.1f}s")
    return worst_df


def compute_cluster_props_and_heterogeneity(df):
    """
    Cluster proportions (5) + coefficient of variation for key features (5).
    """
    print("[6/6] Computing cluster proportions + heterogeneity (CV) ...")
    t0 = time.time()

    # Cluster proportions
    ct = pd.crosstab(df["slide"], df["cluster"], normalize="index")
    ct.columns = [f"cluster_{int(c)}_prop" for c in ct.columns]

    # Coefficient of variation for key features
    available_cv = [c for c in CV_COLS if c in df.columns]
    grouped = df.groupby("slide")
    cv_results = {}
    for col in available_cv:
        mean = grouped[col].mean()
        std = grouped[col].std()
        cv_results[f"{col}_cv"] = std / mean.replace(0, np.nan)

    cv_df = pd.DataFrame(cv_results)
    combined = ct.join(cv_df, how="left")

    elapsed = time.time() - t0
    print(f"       {ct.shape[1]} cluster props + {cv_df.shape[1]} CV features, {elapsed:.1f}s")
    return combined


def main():
    print("=" * 70)
    print("BUILD SLIDE FEATURES — Enhanced Feature Engineering for RCC Grading")
    print("=" * 70)
    t_start = time.time()

    # Load data
    df = load_data()

    # Compute all feature groups
    dist_df = compute_distribution_stats(df)
    cluster_morph_df = compute_per_cluster_morphology(df)
    nucleolus_df = compute_nucleolus_features(df)
    worst_df = compute_worst_area_pooling(df)
    props_cv_df = compute_cluster_props_and_heterogeneity(df)

    # Join all on slide index
    print("\nJoining all feature groups ...")
    slide_df = dist_df
    for other in [cluster_morph_df, nucleolus_df, worst_df, props_cv_df]:
        slide_df = slide_df.join(other, how="left")

    # Clean up
    slide_df = slide_df.replace([np.inf, -np.inf], np.nan)
    slide_df.index.name = "slide"

    # Summary
    n_nan_cols = (slide_df.isna().all()).sum()
    print(f"\nFinal shape: {slide_df.shape[0]} slides x {slide_df.shape[1]} features")
    if n_nan_cols > 0:
        print(f"WARNING: {n_nan_cols} all-NaN columns (will be dropped)")
        slide_df = slide_df.dropna(axis=1, how="all")
        print(f"After dropping: {slide_df.shape[0]} slides x {slide_df.shape[1]} features")

    # Save
    slide_df.to_csv(OUTPUT_CSV)
    elapsed = time.time() - t_start
    print(f"\nSaved to {OUTPUT_CSV}")
    print(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
