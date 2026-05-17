#!/usr/bin/env python3
"""
umap_kmeans_v3.py — Unsupervised analysis of v3 nuclear morphology features.

1. Load consolidated_v3.csv
2. Subsample 500k rows for UMAP
3. Impute + StandardScaler
4. UMAP (2D)
5. K-means (k=5,8,10,15) with silhouette scoring
6. Assign clusters to full dataset via batched UMAP transform
7. Save updated CSV, UMAP plot, silhouette table
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
import umap

# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════
RESULTS_DIR    = "/mnt/lab/digitalpathology/noah_kidney_nuclei/v3_reseg/results"
INPUT_CSV      = os.path.join(RESULTS_DIR, "consolidated_v3.csv")
OUTPUT_CSV     = INPUT_CSV   # overwrite with UMAP1/UMAP2/cluster columns added
UMAP_PLOT      = os.path.join(RESULTS_DIR, "umap_kmeans_v3.jpg")
SILHOUETTE_CSV = os.path.join(RESULTS_DIR, "silhouette_scores_v3.csv")

SUBSAMPLE_N  = 500_000
RANDOM_STATE = 42
BATCH_SIZE   = 100_000

EXCLUDE_COLS = [
    "slide", "patch_top_y", "patch_left_x",
    "centroid_x_in_patch", "centroid_y_in_patch",
    "centroid_x_abs", "centroid_y_abs",
    "nucleus_label",
]

K_VALUES = [5, 8, 10, 15]


def main():
    # ─── Load ───
    print(f"[1/10] Loading {INPUT_CSV} ...")
    df = pd.read_csv(INPUT_CSV)
    print(f"       Loaded {len(df):,} nuclei, {len(df.columns)} columns")

    # ─── Select numeric features ───
    print("[2/10] Selecting numeric features ...")
    feature_cols = [c for c in df.columns
                    if c not in EXCLUDE_COLS
                    and df[c].dtype in ("float64", "float32", "int64", "int32")]
    print(f"       Using {len(feature_cols)} feature columns")

    # ─── Subsample ───
    print(f"[3/10] Subsampling {SUBSAMPLE_N:,} rows ...")
    n = min(SUBSAMPLE_N, len(df))
    idx_sub = df.sample(n=n, random_state=RANDOM_STATE).index
    df_sub  = df.loc[idx_sub, feature_cols].copy()

    # ─── Impute ───
    print("[4/10] Imputing missing values ...")
    nucleolus_cols = [c for c in feature_cols if "nucleolus" in c.lower()]
    for c in nucleolus_cols:
        df_sub[c] = df_sub[c].fillna(0)
        df[c]     = df[c].fillna(0)

    imputer  = SimpleImputer(strategy="median")
    X_sub    = imputer.fit_transform(df_sub.values)

    # ─── Scale ───
    print("[5/10] Scaling features ...")
    scaler       = StandardScaler()
    X_sub_scaled = scaler.fit_transform(X_sub)

    # ─── UMAP ───
    print("[6/10] Running UMAP on subsample ...")
    umap_model = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric="euclidean",
        random_state=RANDOM_STATE,
        verbose=True,
        n_jobs=-1,
    )
    embedding_sub = umap_model.fit_transform(X_sub_scaled)
    print(f"       UMAP embedding shape: {embedding_sub.shape}")

    # ─── K-means on UMAP embedding (subsample) — for silhouette + visualization ───
    print(f"[7/10] Running K-means on UMAP subsample (k={K_VALUES}) ...")
    sil_results = []
    best_k, best_sil, best_labels_sub = None, -1, None
    best_km_umap = None  # KMeans in UMAP space (for plot only)

    for k in K_VALUES:
        km       = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE, batch_size=10000)
        labels_k = km.fit_predict(embedding_sub)
        sil      = silhouette_score(embedding_sub, labels_k, sample_size=min(50000, n))
        sil_results.append({"k": k, "silhouette_score": round(sil, 5)})
        print(f"       k={k:>2d}  silhouette={sil:.5f}")
        if sil > best_sil:
            best_sil, best_k, best_labels_sub, best_km_umap = sil, k, labels_k, km

    print(f"       Best k={best_k} (silhouette={best_sil:.5f})")
    pd.DataFrame(sil_results).to_csv(SILHOUETTE_CSV, index=False)
    print(f"       Saved {SILHOUETTE_CSV}")

    # ─── Fit a separate KMeans in scaled feature space for full-dataset assignment ───
    # UMAP transform of 57M rows is memory-prohibitive (>200 GB).
    # Instead we fit MiniBatchKMeans directly in the 30D scaled feature space on the
    # same 500K subsample, using best_k determined above, then predict in 100K batches.
    # Cluster IDs are matched to UMAP-space clusters by Hungarian assignment so the
    # cluster numbering is consistent with the visualization.
    print(f"[8/10] Fitting feature-space KMeans (k={best_k}) for full-dataset cluster assignment ...")
    from scipy.optimize import linear_sum_assignment

    km_feat = MiniBatchKMeans(n_clusters=best_k, random_state=RANDOM_STATE, batch_size=10000)
    feat_labels_sub = km_feat.fit_predict(X_sub_scaled)

    # Match feature-space cluster IDs to UMAP-space cluster IDs via confusion matrix
    conf = np.zeros((best_k, best_k), dtype=np.int64)
    for u, f in zip(best_labels_sub, feat_labels_sub):
        conf[u, f] += 1
    row_ind, col_ind = linear_sum_assignment(-conf)
    remap = np.zeros(best_k, dtype=np.int32)
    for r, c in zip(row_ind, col_ind):
        remap[c] = r   # feature-space label c → UMAP-space label r

    print(f"       Cluster remapping: {dict(enumerate(remap))}")

    # Assign clusters for full dataset in batches — only load one batch at a time
    print(f"       Assigning clusters for {len(df):,} nuclei in {BATCH_SIZE:,}-row batches ...")
    n_full       = len(df)
    cluster_full = np.empty(n_full, dtype=np.int32)

    for start in range(0, n_full, BATCH_SIZE):
        end   = min(start + BATCH_SIZE, n_full)
        batch = df[feature_cols].iloc[start:end].fillna(df[feature_cols].median()).values
        batch_scaled  = scaler.transform(imputer.transform(batch))
        raw_labels    = km_feat.predict(batch_scaled)
        cluster_full[start:end] = remap[raw_labels]
        if (end // BATCH_SIZE) % 10 == 0 or end == n_full:
            print(f"       Assigned {end:,}/{n_full:,} rows")

    df["cluster"] = cluster_full
    # UMAP1/UMAP2 only available for the subsample — set to NaN for non-subsample rows
    df["UMAP1"] = np.nan
    df["UMAP2"] = np.nan
    df.loc[idx_sub, "UMAP1"] = embedding_sub[:, 0].astype(np.float32)
    df.loc[idx_sub, "UMAP2"] = embedding_sub[:, 1].astype(np.float32)

    # ─── Save updated CSV ───
    print(f"[9/10] Saving updated CSV to {OUTPUT_CSV} ...")
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"       Saved {len(df):,} rows, {len(df.columns)} columns")

    # ─── Visualization ───
    print("[10/10] Creating UMAP visualization ...")
    sub_umap1   = embedding_sub[:, 0]
    sub_umap2   = embedding_sub[:, 1]
    sub_cluster = cluster_full[idx_sub.values]

    fig, axes = plt.subplots(1, 2, figsize=(12, 10))

    ax = axes[0]
    ax.scatter(sub_umap1, sub_umap2, c=sub_cluster,
               cmap="tab20", s=0.3, alpha=0.5, rasterized=True)
    for cl in range(best_k):
        mask = sub_cluster == cl
        if mask.sum() > 0:
            ax.annotate(str(cl), (sub_umap1[mask].mean(), sub_umap2[mask].mean()),
                        fontsize=10, fontweight="bold", ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))
    ax.set_title(f"UMAP — K-means (k={best_k}, sil={best_sil:.3f})")
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")

    ax2 = axes[1]
    hem_col = "mean_hematoxylin_OD"
    if hem_col in df.columns:
        hem_vals = df.loc[idx_sub, hem_col].values
        sc2 = ax2.scatter(sub_umap1, sub_umap2, c=hem_vals,
                          cmap="viridis", s=0.3, alpha=0.5, rasterized=True)
        plt.colorbar(sc2, ax=ax2, label="mean_hematoxylin_OD")
    ax2.set_title("UMAP — Hematoxylin OD")
    ax2.set_xlabel("UMAP1"); ax2.set_ylabel("UMAP2")

    plt.tight_layout()
    fig.savefig(UMAP_PLOT, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"       Saved {UMAP_PLOT}")
    print("[DONE]")


if __name__ == "__main__":
    main()
