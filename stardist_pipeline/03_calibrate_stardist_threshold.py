#!/usr/bin/env python3
"""
calibrate_stardist.py — StarDist calibration for v3 nuclear segmentation.

Tests StarDist `2D_versatile_he` at 5 prob_thresh values on 4 patches from
each of 4 representative slides (G1/G2/G3/G4).

prob_thresh controls detection sensitivity:
  lower  → more nuclei detected (including weak/uncertain ones)
  higher → fewer, more confident detections only

Output:
  v3_reseg/results/calibration/stardist_grid_<grade>.png
  v3_reseg/results/calibration/stardist_summary.csv

Usage:
  sbatch submit_calibrate_stardist.sh
"""

import os, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import openslide
from skimage.color import rgb2hed, rgb2gray
from skimage import measure, exposure, color, filters, morphology

# ── Config ───────────────────────────────────────────────────────────────────
PATCH_SIZE  = 512
N_PATCHES   = 4
TISSUE_FRAC = 0.20
RANDOM_SEED = 42
NMS_THRESH  = 0.3   # fixed; controls overlap suppression

# prob_thresh values to sweep (StarDist default is 0.5)
PROB_THRESHOLDS = [0.2, 0.35, 0.5, 0.65, 0.8]

OUT_DIR = "/mnt/lab/digitalpathology/noah_kidney_nuclei/v3_reseg/results/calibration"

SLIDES = {
    "G1": "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only/TCGA-EU-5904-01Z-00-DX1.1eb3086c-abb3-4640-838d-6b1a8fb4ff4d.svs",
    "G2": "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only/TCGA-BP-4162-01Z-00-DX1.cb017dff-4a35-4e33-92a7-2006973ad6bf.svs",
    "G3": "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only/TCGA-B0-5088-01Z-00-DX1.69bb79f8-33cc-4c9c-be63-323e5470fdde.svs",
    "G4": "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only/TCGA-BP-4352-01Z-00-DX1.fc671377-0f49-4a28-93fe-0409be6a7473.svs",
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def tissue_mask(slide):
    W, H = slide.dimensions
    scale = max(1, max(W, H) / 4096)
    thumb = np.array(slide.get_thumbnail((int(W/scale), int(H/scale))).convert("RGB"))
    eq  = exposure.equalize_adapthist(thumb)
    hsv = color.rgb2hsv(eq)
    sat = filters.gaussian(hsv[..., 1], sigma=1.0) > 0.15
    gray = color.rgb2gray(eq)
    dark = gray < filters.threshold_otsu(gray)
    mask = morphology.remove_small_objects(sat & dark, 64).astype(np.uint8)
    return scale, mask


def sample_tissue_patches(slide, mask, scale, n, patch_size, seed):
    W, H = slide.dimensions
    rng = np.random.default_rng(seed)
    candidates = []
    for y in range(0, H - patch_size, patch_size):
        for x in range(0, W - patch_size, patch_size):
            cx, cy = x + patch_size // 2, y + patch_size // 2
            mx, my = int(cx / scale), int(cy / scale)
            if 0 <= my < mask.shape[0] and 0 <= mx < mask.shape[1] and mask[my, mx]:
                candidates.append((x, y))
    if not candidates:
        return []
    rng.shuffle(candidates)
    patches = []
    for x, y in candidates:
        if len(patches) >= n:
            break
        tile = np.array(slide.read_region((x, y), 0, (patch_size, patch_size)).convert("RGB"))[..., :3]
        g = rgb2gray(tile)
        thr = filters.threshold_otsu(g)
        if (g < thr).mean() >= TISSUE_FRAC:
            patches.append((x, y, tile))
    return patches


def normalize_he_for_stardist(tile_rgb):
    """
    StarDist 2D_versatile_he expects a normalised RGB image (H, W, 3).
    Normalise each channel independently using 1st-99th percentile,
    which is StarDist's recommended normalisation for H&E.
    """
    img = tile_rgb.astype(np.float32)
    out = np.empty_like(img)
    for c in range(3):
        lo, hi = np.percentile(img[..., c], [1, 99])
        out[..., c] = np.clip((img[..., c] - lo) / (hi - lo + 1e-8), 0, 1)
    return out


def run_stardist(model, img_norm, prob_thresh, nms_thresh):
    """Run StarDist on a normalised float32 image."""
    labels, _ = model.predict_instances(
        img_norm,
        prob_thresh=prob_thresh,
        nms_thresh=nms_thresh,
    )
    return labels


def nucleus_stats(labels):
    if labels.max() == 0:
        return 0, float("nan"), float("nan"), float("nan")
    props = measure.regionprops(labels)
    diams = np.array([r.equivalent_diameter for r in props])
    areas = np.array([r.area for r in props])
    return (
        len(diams),
        float(np.median(diams)),
        float(np.percentile(diams, 75)),
        float(np.median(areas)),
    )


def overlay_contours(tile_rgb, labels, line_color=(0, 230, 150)):
    out = tile_rgb.copy()
    for r in measure.regionprops(labels):
        m = (labels == r.label).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, line_color, 1)
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading StarDist 2D_versatile_he model ...")
    from stardist.models import StarDist2D
    model = StarDist2D.from_pretrained("2D_versatile_he")
    print("Model loaded.")

    summary_rows = []

    for grade, svs_path in SLIDES.items():
        print(f"\n{'='*60}")
        print(f"Grade {grade}: {os.path.basename(svs_path)}")

        slide = openslide.OpenSlide(svs_path)
        scale, mask = tissue_mask(slide)
        patches = sample_tissue_patches(slide, mask, scale, N_PATCHES, PATCH_SIZE, RANDOM_SEED)

        if not patches:
            print(f"  [WARN] No tissue patches found for {grade}, skipping.")
            continue
        print(f"  Found {len(patches)} tissue patches")

        n_rows = len(patches)
        n_cols = 1 + len(PROB_THRESHOLDS)   # col 0 = raw H&E + hematoxylin inset
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(n_cols * 3, n_rows * 3),
                                 squeeze=False)
        fig.suptitle(
            f"StarDist calibration — {grade}\n"
            f"(2D_versatile_he | hematoxylin channel | 512px patches | 0.25 um/px)",
            fontsize=10
        )

        axes[0][0].set_title("H&E\n(raw)", fontsize=8)
        for col_i, pt in enumerate(PROB_THRESHOLDS):
            axes[0][col_i + 1].set_title(f"prob={pt}", fontsize=8)

        for row_i, (px, py, tile) in enumerate(patches):
            img_norm = normalize_he_for_stardist(tile)

            # Col 0: raw H&E
            axes[row_i][0].imshow(tile)
            axes[row_i][0].axis("off")
            axes[row_i][0].set_ylabel(f"patch {row_i+1}", fontsize=7)

            for col_i, pt in enumerate(PROB_THRESHOLDS):
                print(f"  patch {row_i+1}/{len(patches)}  prob_thresh={pt} ...", flush=True)
                try:
                    labels = run_stardist(model, img_norm, pt, NMS_THRESH)
                    n, med_d, p75_d, med_a = nucleus_stats(labels)
                    vis = overlay_contours(tile, labels)
                    axes[row_i][col_i + 1].imshow(vis)
                    axes[row_i][col_i + 1].set_title(
                        f"n={n}  med={med_d:.0f}px\n({med_d*0.2527:.1f}um)",
                        fontsize=7
                    )
                    summary_rows.append({
                        "grade": grade,
                        "patch": row_i + 1,
                        "patch_x": px,
                        "patch_y": py,
                        "prob_thresh": pt,
                        "n_nuclei": n,
                        "median_diam_px": round(med_d, 1),
                        "p75_diam_px": round(p75_d, 1),
                        "median_diam_um": round(med_d * 0.2527, 2),
                        "median_area_px2": round(med_a, 1),
                    })
                except Exception as e:
                    print(f"    [ERROR] prob={pt}: {e}")
                    axes[row_i][col_i + 1].text(
                        0.5, 0.5, f"ERROR\n{e}",
                        ha="center", va="center",
                        transform=axes[row_i][col_i + 1].transAxes,
                        fontsize=6, color="red"
                    )
                axes[row_i][col_i + 1].axis("off")

        plt.tight_layout()
        out_png = os.path.join(OUT_DIR, f"stardist_grid_{grade}.png")
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out_png}")
        slide.close()

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        csv_path = os.path.join(OUT_DIR, "stardist_summary.csv")
        df.to_csv(csv_path, index=False)
        print(f"\nSummary CSV: {csv_path}")

        print("\n── Median nucleus diameter (um) by grade × prob_thresh ──")
        pivot = df.pivot_table(
            index="prob_thresh", columns="grade",
            values="median_diam_um", aggfunc="mean"
        ).round(2)
        print(pivot.to_string())

        print("\n── Mean nucleus count per patch ──")
        count_pivot = df.pivot_table(
            index="prob_thresh", columns="grade",
            values="n_nuclei", aggfunc="mean"
        ).round(1)
        print(count_pivot.to_string())

    print("\nDone. Review grid PNGs in:", OUT_DIR)


if __name__ == "__main__":
    main()
