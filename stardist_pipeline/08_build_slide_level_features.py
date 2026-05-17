#!/usr/bin/env python3
"""
build_slide_features_v3.py — Slide-level feature engineering for v3 RCC pipeline.

Reads consolidated_v3.csv (with UMAP1/UMAP2/cluster columns added by umap_kmeans_v3.py)
and produces slide_features_v3.csv (~519 slides x ~418 features):
  1. Distribution statistics (mean, std, median, p10, p90, skew, kurtosis, IQR) — 30 feats x 8 stats
  2. Per-cluster morphology means — 30 feats x N clusters
  3. Nucleolus-derived features (8)
  4. Worst-area pooling (top 1%/5% of 5 key features)
  5. Cluster proportions
  6. Heterogeneity / coefficient of variation (5)
"""

import os, sys, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════
PROJECT    = "/mnt/lab/digitalpathology/noah_kidney_nuclei"
RESULTS    = os.path.join(PROJECT, "v3_reseg", "results")
INPUT_CSV  = os.path.join(RESULTS, "consolidated_v3.csv")
OUTPUT_CSV = os.path.join(RESULTS, "slide_features_v3.csv")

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

WORST_AREA_COLS = [
    "area_px", "mean_hematoxylin_OD", "largest_nucleolus_area_px",
    "circularity", "eccentricity",
]

CV_COLS = [
    "area_px", "eccentricity", "circularity",
    "mean_hematoxylin_OD", "nucleolus_to_nucleus_area_ratio",
]

LOAD_COLS = ["slide", "cluster"] + NUMERIC_COLS


def load_data():
    print(f"[1/6] Loading {INPUT_CSV} ...")
    t0 = time.time()
    all_cols = pd.read_csv(INPUT_CSV, nrows=0).columns.tolist()
    use_cols = [c for c in LOAD_COLS if c in all_cols]
    missing  = [c for c in LOAD_COLS if c not in all_cols]
    if missing:
        print(f"       WARNING: missing columns: {missing}")
    df = pd.read_csv(INPUT_CSV, usecols=use_cols)
    print(f"       Loaded {len(df):,} nuclei, {df['slide'].nunique()} slides in {time.time()-t0:.1f}s")
    return df


def compute_distribution_stats(df):
    print("[2/6] Computing distribution statistics (30 features x 8 stats) ...")
    t0 = time.time()
    available = [c for c in NUMERIC_COLS if c in df.columns]
    grouped   = df.groupby("slide")
    results   = {}
    for col in available:
        g = grouped[col]
        results[f"{col}_mean"]     = g.mean()
        results[f"{col}_std"]      = g.std()
        results[f"{col}_median"]   = g.median()
        results[f"{col}_p10"]      = g.quantile(0.10)
        results[f"{col}_p90"]      = g.quantile(0.90)
        results[f"{col}_skew"]     = g.apply(lambda x: x.skew())
        results[f"{col}_kurtosis"] = g.apply(lambda x: x.kurtosis())
        results[f"{col}_iqr"]      = g.apply(lambda x: np.nanpercentile(x, 75) - np.nanpercentile(x, 25))
    dist_df = pd.DataFrame(results)
    print(f"       {dist_df.shape[1]} distribution features, {time.time()-t0:.1f}s")
    return dist_df


def compute_per_cluster_morphology(df):
    print("[3/6] Computing per-cluster morphology ...")
    t0       = time.time()
    available = [c for c in NUMERIC_COLS if c in df.columns]
    clusters  = sorted(df["cluster"].dropna().unique())
    print(f"       Found {len(clusters)} clusters: {clusters}")
    results  = {}
    for cluster_id in clusters:
        grouped = df[df["cluster"] == cluster_id].groupby("slide")
        for col in available:
            results[f"{col}_cluster{int(cluster_id)}_mean"] = grouped[col].mean()
    clust_df = pd.DataFrame(results)
    print(f"       {clust_df.shape[1]} per-cluster features, {time.time()-t0:.1f}s")
    return clust_df


def compute_nucleolus_features(df):
    print("[4/6] Computing nucleolus-derived features ...")
    t0 = time.time()
    if "nucleolus_count" not in df.columns:
        print("       WARNING: nucleolus_count not found, returning empty")
        return pd.DataFrame(index=df["slide"].unique())
    grouped  = df.groupby("slide")
    results  = {}
    results["pct_nucleolus_positive"] = grouped["nucleolus_count"].apply(lambda x: (x > 0).mean())
    results["pct_multi_nucleolus"]    = grouped["nucleolus_count"].apply(lambda x: (x > 1).mean())
    if "largest_nucleolus_area_px" in df.columns:
        results["cond_mean_nucleolus_area"] = grouped.apply(
            lambda g: g.loc[g["nucleolus_count"] > 0, "largest_nucleolus_area_px"].mean()
                      if (g["nucleolus_count"] > 0).any() else 0.0)
        results["p90_nucleolus_area"]  = grouped["largest_nucleolus_area_px"].quantile(0.90)
        results["max_nucleolus_area"]  = grouped["largest_nucleolus_area_px"].max()
    if "nucleolus_to_nucleus_area_ratio" in df.columns:
        results["cond_mean_nucleolus_ratio"] = grouped.apply(
            lambda g: g.loc[g["nucleolus_count"] > 0, "nucleolus_to_nucleus_area_ratio"].mean()
                      if (g["nucleolus_count"] > 0).any() else 0.0)
    if "max_nucleolus_OD" in df.columns:
        results["p90_nucleolus_OD"]      = grouped["max_nucleolus_OD"].quantile(0.90)
        results["max_nucleolus_OD_slide"] = grouped["max_nucleolus_OD"].max()
    nuc_df = pd.DataFrame(results)
    print(f"       {nuc_df.shape[1]} nucleolus features, {time.time()-t0:.1f}s")
    return nuc_df


def compute_worst_area_pooling(df):
    print("[5/6] Computing worst-area pooling (top-1%/top-5%) ...")
    t0       = time.time()
    available = [c for c in WORST_AREA_COLS if c in df.columns]
    grouped  = df.groupby("slide")
    results  = {}
    for col in available:
        if col == "circularity":
            results[f"{col}_bottom1pct"] = grouped[col].apply(
                lambda x: x.nsmallest(max(1, len(x) // 100)).mean())
            results[f"{col}_bottom5pct"] = grouped[col].apply(
                lambda x: x.nsmallest(max(1, len(x) // 20)).mean())
        else:
            results[f"{col}_top1pct"] = grouped[col].apply(
                lambda x: x.nlargest(max(1, len(x) // 100)).mean())
            results[f"{col}_top5pct"] = grouped[col].apply(
                lambda x: x.nlargest(max(1, len(x) // 20)).mean())
    worst_df = pd.DataFrame(results)
    print(f"       {worst_df.shape[1]} worst-area features, {time.time()-t0:.1f}s")
    return worst_df


def compute_cluster_props_and_heterogeneity(df):
    print("[6/6] Computing cluster proportions + heterogeneity (CV) ...")
    t0 = time.time()
    ct = pd.crosstab(df["slide"], df["cluster"], normalize="index")
    ct.columns = [f"cluster_{int(c)}_prop" for c in ct.columns]
    available_cv = [c for c in CV_COLS if c in df.columns]
    grouped      = df.groupby("slide")
    cv_results   = {}
    for col in available_cv:
        mean = grouped[col].mean()
        std  = grouped[col].std()
        cv_results[f"{col}_cv"] = std / mean.replace(0, np.nan)
    cv_df    = pd.DataFrame(cv_results)
    combined = ct.join(cv_df, how="left")
    print(f"       {ct.shape[1]} cluster props + {cv_df.shape[1]} CV features, {time.time()-t0:.1f}s")
    return combined


def main():
    print("=" * 70)
    print("BUILD SLIDE FEATURES v3 — Feature Engineering for RCC Grading")
    print("=" * 70)
    t_start = time.time()

    df = load_data()

    dist_df        = compute_distribution_stats(df)
    cluster_morph  = compute_per_cluster_morphology(df)
    nucleolus_df   = compute_nucleolus_features(df)
    worst_df       = compute_worst_area_pooling(df)
    props_cv_df    = compute_cluster_props_and_heterogeneity(df)

    print("\nJoining all feature groups ...")
    slide_df = dist_df
    for other in [cluster_morph, nucleolus_df, worst_df, props_cv_df]:
        slide_df = slide_df.join(other, how="left")

    slide_df = slide_df.replace([np.inf, -np.inf], np.nan)
    slide_df.index.name = "slide"

    n_nan_cols = (slide_df.isna().all()).sum()
    print(f"\nFinal shape: {slide_df.shape[0]} slides x {slide_df.shape[1]} features")
    if n_nan_cols > 0:
        print(f"WARNING: {n_nan_cols} all-NaN columns — dropping")
        slide_df = slide_df.dropna(axis=1, how="all")
        print(f"After dropping: {slide_df.shape[0]} slides x {slide_df.shape[1]} features")

    slide_df.to_csv(OUTPUT_CSV)
    elapsed = time.time() - t_start
    print(f"\nSaved to {OUTPUT_CSV}")
    print(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
