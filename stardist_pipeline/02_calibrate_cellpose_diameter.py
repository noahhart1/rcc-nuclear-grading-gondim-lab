#!/usr/bin/env python3
"""
calibrate_diameter.py — Visual calibration for Cellpose v3 nuclear segmentation.

Tests the Cellpose `nuclei` model at 5 candidate diameters on 4 patches from
each of 4 representative slides (G1/G2/G3/G4). Saves a grid image and a
summary CSV so you can pick the best diameter before running the full 519-slide job.

Output:
  v3_reseg/results/calibration/diameter_grid_<slide_grade>.png  — one per slide
  v3_reseg/results/calibration/diameter_summary.csv             — nuclei count + size stats

Usage:
  source /home/nlhart02/rccdp/bin/activate
  python calibrate_diameter.py
  # or as a SLURM job: sbatch submit_calibrate.sh
"""

import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openslide
from skimage.color import rgb2hed, rgb2gray
from skimage import measure, exposure, color, filters, morphology
from skimage import util as skutil

# ── Config ──────────────────────────────────────────────────────────────────
PATCH_SIZE   = 512          # pixels at level 0
N_PATCHES    = 4            # patches per slide
DIAMETERS    = [25, 35, 45, 55, 65]   # candidate Cellpose diameters to test
TISSUE_FRAC  = 0.20         # minimum tissue fraction to accept a patch
RANDOM_SEED  = 42

OUT_DIR = "/mnt/lab/digitalpathology/noah_kidney_nuclei/v3_reseg/results/calibration"

SLIDES = {
    "G1": "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only/TCGA-EU-5904-01Z-00-DX1.1eb3086c-abb3-4640-838d-6b1a8fb4ff4d.svs",
    "G2": "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only/TCGA-BP-4162-01Z-00-DX1.cb017dff-4a35-4e33-92a7-2006973ad6bf.svs",
    "G3": "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only/TCGA-B0-5088-01Z-00-DX1.69bb79f8-33cc-4c9c-be63-323e5470fdde.svs",
    "G4": "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only/TCGA-BP-4352-01Z-00-DX1.fc671377-0f49-4a28-93fe-0409be6a7473.svs",
}

# ── Helpers ──────────────────────────────────────────────────────────────────
def tissue_mask(slide):
    """Return thumbnail + scale + binary tissue mask."""
    W, H = slide.dimensions
    scale = max(1, max(W, H) / 4096)
    thumb = np.array(slide.get_thumbnail((int(W/scale), int(H/scale))).convert("RGB"))
    eq  = exposure.equalize_adapthist(thumb)
    hsv = color.rgb2hsv(eq)
    sat = filters.gaussian(hsv[..., 1], sigma=1.0) > 0.15
    gray = color.rgb2gray(eq)
    dark = gray < filters.threshold_otsu(gray)
    mask = morphology.remove_small_objects(sat & dark, 64).astype(np.uint8)
    return thumb, scale, mask


def sample_tissue_patches(slide, mask, scale, n, patch_size, seed):
    """Randomly sample n tissue-rich patches from across the WSI."""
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


def hematoxylin_channel(tile_rgb):
    """Return hematoxylin OD channel as uint8, ready for Cellpose."""
    hed = rgb2hed(tile_rgb)
    h = hed[..., 0]
    # Normalise to [0,1] then convert to uint8
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    return skutil.img_as_ubyte(h)


def run_cellpose(img_uint8, diameter):
    """Run Cellpose nuclei model. Returns label mask."""
    from cellpose import models as cp_models
    CellposeClass = getattr(cp_models, "Cellpose", None) or getattr(cp_models, "CellposeModel", None)
    try:
        use_gpu = cp_models.use_gpu()
    except Exception:
        use_gpu = True
    model = CellposeClass(model_type="nuclei", gpu=use_gpu)
    res = model.eval(img_uint8, diameter=diameter, cellprob_threshold=0.0, flow_threshold=0.4)
    return res[0] if isinstance(res, tuple) else res


def nucleus_stats(labels):
    """Return count and median equivalent diameter from a label mask."""
    if labels.max() == 0:
        return 0, float("nan"), float("nan")
    props = measure.regionprops(labels)
    diams = [r.equivalent_diameter for r in props]
    return len(diams), float(np.median(diams)), float(np.percentile(diams, 75))


def overlay_contours(tile_rgb, labels, color=(0, 255, 180)):
    """Draw coloured outlines on a copy of tile_rgb."""
    import cv2
    out = tile_rgb.copy()
    for r in measure.regionprops(labels):
        m = (labels == r.label).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 1)
    return out


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary_rows = []

    for grade, svs_path in SLIDES.items():
        print(f"\n{'='*60}")
        print(f"Grade {grade}: {os.path.basename(svs_path)}")

        slide = openslide.OpenSlide(svs_path)
        _, scale, mask = tissue_mask(slide)
        patches = sample_tissue_patches(slide, mask, scale, N_PATCHES, PATCH_SIZE, RANDOM_SEED)

        if not patches:
            print(f"  [WARN] No tissue patches found for {grade}, skipping.")
            continue

        print(f"  Found {len(patches)} tissue patches")

        # Grid: rows = patches, cols = diameters  (+ col 0 = raw H-channel)
        n_rows = len(patches)
        n_cols = 1 + len(DIAMETERS)   # col 0 = raw hematoxylin image
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(n_cols * 3, n_rows * 3),
                                 squeeze=False)
        fig.suptitle(f"Diameter calibration — {grade}\n"
                     f"(Cellpose nuclei model | 512px patches | 0.25 um/px)",
                     fontsize=11)

        for col_i, diam in enumerate(DIAMETERS):
            axes[0][col_i + 1].set_title(f"d={diam}px\n({diam*0.2527:.0f} um)",
                                         fontsize=8)

        axes[0][0].set_title("Hematoxylin\nchannel (input)", fontsize=8)

        for row_i, (px, py, tile) in enumerate(patches):
            h_img = hematoxylin_channel(tile)

            # Col 0: raw hematoxylin
            axes[row_i][0].imshow(h_img, cmap="gray")
            axes[row_i][0].axis("off")
            axes[row_i][0].set_ylabel(f"patch {row_i+1}", fontsize=7)

            for col_i, diam in enumerate(DIAMETERS):
                print(f"  patch {row_i+1}/{len(patches)}  diameter={diam} ...", flush=True)
                try:
                    labels = run_cellpose(h_img, diam)
                    n, med_d, p75_d = nucleus_stats(labels)
                    vis = overlay_contours(tile, labels)
                    axes[row_i][col_i + 1].imshow(vis)
                    axes[row_i][col_i + 1].set_title(
                        f"n={n}  med={med_d:.0f}px", fontsize=7)
                    summary_rows.append({
                        "grade": grade,
                        "patch": row_i + 1,
                        "patch_x": px,
                        "patch_y": py,
                        "diameter": diam,
                        "n_nuclei": n,
                        "median_diam_px": round(med_d, 1),
                        "p75_diam_px": round(p75_d, 1),
                        "median_diam_um": round(med_d * 0.2527, 2),
                    })
                except Exception as e:
                    print(f"    [ERROR] d={diam}: {e}")
                    axes[row_i][col_i + 1].text(0.5, 0.5, f"ERROR\n{e}",
                                                ha="center", va="center",
                                                transform=axes[row_i][col_i+1].transAxes,
                                                fontsize=6, color="red")
                axes[row_i][col_i + 1].axis("off")

        plt.tight_layout()
        out_png = os.path.join(OUT_DIR, f"diameter_grid_{grade}.png")
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out_png}")
        slide.close()

    # Save summary CSV
    if summary_rows:
        df = pd.DataFrame(summary_rows)
        csv_path = os.path.join(OUT_DIR, "diameter_summary.csv")
        df.to_csv(csv_path, index=False)
        print(f"\nSummary CSV: {csv_path}")

        print("\n── Median nucleus diameter by grade × diameter setting ──")
        pivot = df.pivot_table(
            index="diameter", columns="grade",
            values="median_diam_um", aggfunc="mean"
        ).round(2)
        print(pivot.to_string())

        print("\n── Mean nucleus count per patch ──")
        count_pivot = df.pivot_table(
            index="diameter", columns="grade",
            values="n_nuclei", aggfunc="mean"
        ).round(1)
        print(count_pivot.to_string())

    print("\nDone. Review the grid PNGs in:", OUT_DIR)


if __name__ == "__main__":
    main()
