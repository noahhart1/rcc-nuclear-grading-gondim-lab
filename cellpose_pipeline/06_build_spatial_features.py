#!/usr/bin/env python3
"""
build_spatial_features.py — Phase 3: Spatial feature engineering for RCC grade prediction.

Reads consolidated_v2.csv (12.6M nuclei with spatial coordinates) and produces
slide_spatial_features.csv (~519 rows x ~129 features) with:
  1. Patch-level hierarchy (64) — per-patch morphology stats, then slide-level aggregation
  2. KNN local variation (29) — local heterogeneity of key features among neighbors
  3. Spatial cluster organization (11) — cluster mixing entropy, boundary fractions
  4. Density hotspots (17) — local density, hotspot morphology ratios, correlations
  5. Delaunay graph (8) — edge length stats, degree distribution, cross-cluster edges

Output: results/slide_spatial_features.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.spatial import KDTree, Delaunay
from scipy import stats as scipy_stats
import warnings
warnings.filterwarnings("ignore")

sys.stdout.reconfigure(line_buffering=True)

# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════
PROJECT = "/mnt/lab/digitalpathology/noah_kidney_nuclei"
RESULTS = os.path.join(PROJECT, "results")
INPUT_CSV = os.path.join(RESULTS, "consolidated_v2.csv")
OUTPUT_CSV = os.path.join(RESULTS, "slide_spatial_features.csv")

# 8 key morphology features for patch-level hierarchy
KEY_MORPH = [
    "area_px", "eccentricity", "circularity", "mean_hematoxylin_OD",
    "std_hematoxylin_OD", "largest_nucleolus_area_px",
    "nucleolus_to_nucleus_area_ratio", "mean_gray",
]

# 5 features for KNN local variation and density analysis
KNN_MORPH = [
    "area_px", "eccentricity", "circularity",
    "mean_hematoxylin_OD", "largest_nucleolus_area_px",
]

# Columns to load from CSV
SPATIAL_COLS = ["centroid_x_abs", "centroid_y_abs", "patch_top_y", "patch_left_x"]
LOAD_COLS = ["slide", "cluster"] + SPATIAL_COLS + KEY_MORPH

# KNN parameters
K_NEIGHBORS = 10
# Density hotspot parameters
DENSITY_RADIUS = 50.0  # pixels
HOTSPOT_PERCENTILE = 90  # top 10% density = hotspot
# Max nuclei per slide for Delaunay (subsample if larger)
MAX_NUCLEI_DELAUNAY = 50000


# ═══════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════
def load_data():
    """Load consolidated_v2.csv with spatial + morphology columns."""
    print(f"[0/5] Loading {INPUT_CSV} ...")
    t0 = time.time()

    all_cols = pd.read_csv(INPUT_CSV, nrows=0).columns.tolist()
    use_cols = [c for c in LOAD_COLS if c in all_cols]
    missing = [c for c in LOAD_COLS if c not in all_cols]
    if missing:
        print(f"       WARNING: missing columns: {missing}")

    df = pd.read_csv(INPUT_CSV, usecols=use_cols)
    elapsed = time.time() - t0
    print(f"       Loaded {len(df):,} nuclei, {df['slide'].nunique()} slides in {elapsed:.1f}s")
    return df


# ═══════════════════════════════════════════════
# FEATURE GROUP 1: PATCH-LEVEL HIERARCHY (64)
# ═══════════════════════════════════════════════
def compute_patch_hierarchy(slide_data):
    """
    Per-patch mean/std of 8 key morphology features, then slide-level stats.
    Per feature: 6 stats of patch means + 2 stats of patch stds = 8.
    Total: 8 features * 8 stats = 64.
    """
    features = {}

    if "patch_top_y" not in slide_data.columns or "patch_left_x" not in slide_data.columns:
        return features

    patch_groups = slide_data.groupby(["patch_top_y", "patch_left_x"])

    if len(patch_groups) < 3:
        return features

    for feat in KEY_MORPH:
        if feat not in slide_data.columns:
            continue

        patch_means = patch_groups[feat].mean().dropna()
        patch_stds = patch_groups[feat].std().dropna()

        if len(patch_means) < 3:
            continue

        # Slide-level stats of patch means: mean, std, skew, kurtosis, p10, p90
        features[f"patch_{feat}_mean_mean"] = patch_means.mean()
        features[f"patch_{feat}_mean_std"] = patch_means.std()
        features[f"patch_{feat}_mean_skew"] = float(scipy_stats.skew(patch_means))
        features[f"patch_{feat}_mean_kurtosis"] = float(scipy_stats.kurtosis(patch_means))
        features[f"patch_{feat}_mean_p10"] = np.nanpercentile(patch_means, 10)
        features[f"patch_{feat}_mean_p90"] = np.nanpercentile(patch_means, 90)

        # Slide-level stats of patch stds: mean, std
        if len(patch_stds.dropna()) >= 2:
            features[f"patch_{feat}_std_mean"] = patch_stds.mean()
            features[f"patch_{feat}_std_std"] = patch_stds.std()

    return features


# ═══════════════════════════════════════════════
# FEATURE GROUP 2: KNN LOCAL VARIATION (29)
# ═══════════════════════════════════════════════
def compute_knn_features(slide_data, dists, indices):
    """
    Local std and deviation of 5 features among k neighbors.
    Per feature: local_std (mean, std, p90) + local_dev (mean, p90) = 5 stats.
    Plus 4 NN distance stats. Total: 5*5 + 4 = 29.
    """
    features = {}
    n = len(slide_data)

    if n < K_NEIGHBORS + 1:
        return features

    # NN distance stats (dists[:, 0] is self-distance ~0, dists[:, 1:] are true neighbors)
    nn_dists = dists[:, 1:]
    mean_nn = nn_dists.mean(axis=1)

    features["nn_dist_mean"] = np.mean(mean_nn)
    features["nn_dist_std"] = np.std(mean_nn)
    features["nn_dist_p10"] = np.percentile(mean_nn, 10)
    features["nn_dist_p90"] = np.percentile(mean_nn, 90)

    neighbor_indices = indices[:, 1:]

    for feat in KNN_MORPH:
        if feat not in slide_data.columns:
            continue

        values = slide_data[feat].values
        if np.all(np.isnan(values)):
            continue

        # Fill NaN with median for neighbor computation
        median_val = np.nanmedian(values)
        vals = np.where(np.isnan(values), median_val, values)

        # Neighbor values: shape (n, k)
        neighbor_vals = vals[neighbor_indices]

        # Local std: std of k neighbors for each nucleus
        local_std = np.std(neighbor_vals, axis=1)
        # Local deviation: |value - mean(neighbors)|
        local_mean = np.mean(neighbor_vals, axis=1)
        local_dev = np.abs(vals - local_mean)

        # Slide-level stats of local_std: mean, std, p90
        features[f"knn_{feat}_localstd_mean"] = np.mean(local_std)
        features[f"knn_{feat}_localstd_std"] = np.std(local_std)
        features[f"knn_{feat}_localstd_p90"] = np.percentile(local_std, 90)

        # Slide-level stats of local_dev: mean, p90
        features[f"knn_{feat}_localdev_mean"] = np.mean(local_dev)
        features[f"knn_{feat}_localdev_p90"] = np.percentile(local_dev, 90)

    return features


# ═══════════════════════════════════════════════
# FEATURE GROUP 3: SPATIAL CLUSTER ORGANIZATION (11)
# ═══════════════════════════════════════════════
def compute_cluster_organization(slide_data, indices):
    """
    Local cluster mixing entropy, per-cluster entropy, boundary fraction.
    Entropy stats (4) + per-cluster entropy (5) + boundary_frac (1) + cross_cluster_frac (1) = 11.
    """
    features = {}
    n = len(slide_data)

    if "cluster" not in slide_data.columns or n < K_NEIGHBORS + 1:
        return features

    clusters = slide_data["cluster"].values.copy()
    unique_clusters = np.unique(clusters[~np.isnan(clusters)])
    n_clusters = len(unique_clusters)

    if n_clusters < 2:
        return features

    # Fill NaN clusters with most common
    if np.any(np.isnan(clusters)):
        most_common = scipy_stats.mode(clusters[~np.isnan(clusters)], keepdims=False).mode
        clusters = np.where(np.isnan(clusters), most_common, clusters)

    neighbor_indices = indices[:, 1:]
    neighbor_clusters = clusters[neighbor_indices]

    # Local Shannon entropy of cluster labels in each neighborhood
    local_entropies = np.zeros(n)
    for i in range(n):
        _, counts = np.unique(neighbor_clusters[i], return_counts=True)
        probs = counts / counts.sum()
        local_entropies[i] = -np.sum(probs * np.log2(probs + 1e-10))

    features["cluster_entropy_mean"] = np.mean(local_entropies)
    features["cluster_entropy_std"] = np.std(local_entropies)
    features["cluster_entropy_p10"] = np.percentile(local_entropies, 10)
    features["cluster_entropy_p90"] = np.percentile(local_entropies, 90)

    # Per-cluster mean entropy (5 clusters)
    for c in sorted(unique_clusters):
        mask = clusters == c
        if mask.sum() > 0:
            features[f"cluster{int(c)}_entropy_mean"] = np.mean(local_entropies[mask])

    # Cluster boundary fraction: nuclei with at least 1 different-cluster neighbor
    same_cluster = (neighbor_clusters == clusters[:, None])
    has_diff_neighbor = ~same_cluster.all(axis=1)
    features["cluster_boundary_fraction"] = has_diff_neighbor.mean()

    # Cross-cluster neighbor fraction
    features["cross_cluster_neighbor_frac"] = (~same_cluster).mean()

    return features


# ═══════════════════════════════════════════════
# FEATURE GROUP 4: DENSITY HOTSPOTS (17)
# ═══════════════════════════════════════════════
def compute_density_hotspots(slide_data, tree, coords):
    """
    Ball query density, hotspot morphology ratios, density-morphology correlations.
    Density stats (5) + hotspot_frac (1) + density_gini (1) + ratios (5) + correlations (5) = 17.
    """
    features = {}
    n = len(slide_data)

    if n < 20:
        return features

    # Ball query: count neighbors within radius
    counts = tree.query_ball_point(coords, r=DENSITY_RADIUS, return_length=True)
    densities = np.array(counts, dtype=float)

    # Density stats (5)
    features["density_ball_mean"] = np.mean(densities)
    features["density_ball_std"] = np.std(densities)
    features["density_ball_p10"] = np.percentile(densities, 10)
    features["density_ball_p90"] = np.percentile(densities, 90)
    features["density_ball_skew"] = float(scipy_stats.skew(densities))

    # Hotspot identification (top 10% density)
    threshold = np.percentile(densities, HOTSPOT_PERCENTILE)
    hotspot_mask = densities >= threshold
    non_hotspot_mask = ~hotspot_mask

    features["hotspot_fraction"] = hotspot_mask.mean()

    # Gini coefficient of density (concentration measure)
    sorted_d = np.sort(densities)
    n_d = len(sorted_d)
    if np.sum(sorted_d) > 0:
        index = np.arange(1, n_d + 1)
        features["density_gini"] = (
            2 * np.sum(index * sorted_d) / (n_d * np.sum(sorted_d))
            - (n_d + 1) / n_d
        )
    else:
        features["density_gini"] = 0.0

    # Hotspot vs non-hotspot morphology ratios (5)
    for feat in KNN_MORPH:
        if feat not in slide_data.columns:
            continue
        vals = slide_data[feat].values
        hot_mean = np.nanmean(vals[hotspot_mask]) if hotspot_mask.sum() > 0 else np.nan
        non_mean = np.nanmean(vals[non_hotspot_mask]) if non_hotspot_mask.sum() > 0 else np.nan
        if not np.isnan(hot_mean) and not np.isnan(non_mean) and abs(non_mean) > 1e-10:
            features[f"hotspot_ratio_{feat}"] = hot_mean / non_mean
        else:
            features[f"hotspot_ratio_{feat}"] = np.nan

    # Density-morphology Spearman correlations (5)
    for feat in KNN_MORPH:
        if feat not in slide_data.columns:
            continue
        vals = slide_data[feat].values
        valid = ~np.isnan(vals)
        if valid.sum() > 10:
            corr, _ = scipy_stats.spearmanr(densities[valid], vals[valid])
            features[f"density_corr_{feat}"] = corr
        else:
            features[f"density_corr_{feat}"] = np.nan

    return features


# ═══════════════════════════════════════════════
# FEATURE GROUP 5: DELAUNAY GRAPH (8)
# ═══════════════════════════════════════════════
def compute_delaunay_features(coords, clusters):
    """
    Edge length stats, degree distribution, cross-cluster edge fraction.
    Edge stats (4) + degree stats (2) + cross_cluster_frac (1) + long_edge_frac (1) = 8.
    """
    features = {}
    n = len(coords)

    if n < 4:
        return features

    # Subsample if too many nuclei
    if n > MAX_NUCLEI_DELAUNAY:
        rng = np.random.RandomState(42)
        idx = rng.choice(n, MAX_NUCLEI_DELAUNAY, replace=False)
        coords = coords[idx]
        if clusters is not None:
            clusters = clusters[idx]
        n = MAX_NUCLEI_DELAUNAY

    try:
        tri = Delaunay(coords)
    except Exception:
        return features

    # Extract unique edges from simplices
    simplices = tri.simplices
    edges_set = set()
    for s in simplices:
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = min(s[i], s[j]), max(s[i], s[j])
                edges_set.add((a, b))

    if len(edges_set) == 0:
        return features

    edges = np.array(list(edges_set))

    # Edge lengths
    edge_lengths = np.sqrt(
        np.sum((coords[edges[:, 0]] - coords[edges[:, 1]]) ** 2, axis=1)
    )

    features["delaunay_edge_mean"] = np.mean(edge_lengths)
    features["delaunay_edge_std"] = np.std(edge_lengths)
    features["delaunay_edge_p10"] = np.percentile(edge_lengths, 10)
    features["delaunay_edge_p90"] = np.percentile(edge_lengths, 90)

    # Degree distribution
    degrees = np.zeros(n)
    for a, b in edges:
        degrees[a] += 1
        degrees[b] += 1

    features["delaunay_degree_mean"] = np.mean(degrees)
    features["delaunay_degree_std"] = np.std(degrees)

    # Cross-cluster edge fraction
    if clusters is not None:
        cross_cluster = clusters[edges[:, 0]] != clusters[edges[:, 1]]
        features["delaunay_cross_cluster_frac"] = cross_cluster.mean()
    else:
        features["delaunay_cross_cluster_frac"] = np.nan

    # Fraction of long edges (> 2 * median) — indicates spatial gaps
    median_len = np.median(edge_lengths)
    features["delaunay_long_edge_frac"] = (edge_lengths > 2 * median_len).mean()

    return features


# ═══════════════════════════════════════════════
# PER-SLIDE PROCESSING
# ═══════════════════════════════════════════════
def process_slide(slide_name, slide_data):
    """Process one slide: build spatial structures, compute all 5 feature groups."""
    features = {}
    n = len(slide_data)

    # --- Group 1: Patch-level hierarchy (no spatial tree needed) ---
    try:
        g1 = compute_patch_hierarchy(slide_data)
        features.update(g1)
    except Exception:
        pass

    # Need spatial coordinates for groups 2-5
    if "centroid_x_abs" not in slide_data.columns or "centroid_y_abs" not in slide_data.columns:
        return features

    coords = slide_data[["centroid_x_abs", "centroid_y_abs"]].values
    valid_mask = ~np.any(np.isnan(coords), axis=1)
    if valid_mask.sum() < K_NEIGHBORS + 1:
        return features

    # Filter to valid coordinates
    coords_valid = coords[valid_mask]
    slide_valid = slide_data[valid_mask].reset_index(drop=True)

    # Build KD-tree (reused by groups 2, 3, 4)
    tree = KDTree(coords_valid)

    # KNN query (reused by groups 2, 3)
    k_query = min(K_NEIGHBORS + 1, len(coords_valid))  # +1 for self
    dists, indices = tree.query(coords_valid, k=k_query)

    # --- Group 2: KNN local variation ---
    try:
        g2 = compute_knn_features(slide_valid, dists, indices)
        features.update(g2)
    except Exception:
        pass

    # --- Group 3: Spatial cluster organization ---
    try:
        g3 = compute_cluster_organization(slide_valid, indices)
        features.update(g3)
    except Exception:
        pass

    # --- Group 4: Density hotspots ---
    try:
        g4 = compute_density_hotspots(slide_valid, tree, coords_valid)
        features.update(g4)
    except Exception:
        pass

    # --- Group 5: Delaunay graph ---
    try:
        clusters_arr = slide_valid["cluster"].values.copy() if "cluster" in slide_valid.columns else None
        if clusters_arr is not None and np.any(np.isnan(clusters_arr)):
            most_common = scipy_stats.mode(
                clusters_arr[~np.isnan(clusters_arr)], keepdims=False
            ).mode
            clusters_arr = np.where(np.isnan(clusters_arr), most_common, clusters_arr)
        g5 = compute_delaunay_features(coords_valid, clusters_arr)
        features.update(g5)
    except Exception:
        pass

    return features


# ═══════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════
def main():
    print("=" * 70)
    print("PHASE 3: Spatial Feature Engineering for RCC Grading")
    print("=" * 70)
    t_start = time.time()

    df = load_data()

    slides = df["slide"].unique()
    n_slides = len(slides)
    print(f"\nProcessing {n_slides} slides ...")

    all_features = {}
    for i, slide_name in enumerate(slides):
        slide_data = df[df["slide"] == slide_name].copy()

        if (i + 1) % 50 == 0 or i == 0 or (i + 1) == n_slides:
            elapsed = time.time() - t_start
            print(
                f"  [{i+1}/{n_slides}] {slide_name} "
                f"({len(slide_data):,} nuclei, {elapsed:.0f}s elapsed)"
            )

        all_features[slide_name] = process_slide(slide_name, slide_data)

    # Assemble DataFrame
    result_df = pd.DataFrame.from_dict(all_features, orient="index")
    result_df.index.name = "slide"
    result_df = result_df.replace([np.inf, -np.inf], np.nan)

    # Drop all-NaN columns
    n_nan = result_df.isna().all().sum()
    if n_nan > 0:
        print(f"\nWARNING: {n_nan} all-NaN columns, dropping")
        result_df = result_df.dropna(axis=1, how="all")

    # Save
    result_df.to_csv(OUTPUT_CSV)

    elapsed = time.time() - t_start
    print(f"\nFinal shape: {result_df.shape[0]} slides x {result_df.shape[1]} features")
    print(f"Saved to {OUTPUT_CSV}")
    print(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("[DONE]")


if __name__ == "__main__":
    main()
