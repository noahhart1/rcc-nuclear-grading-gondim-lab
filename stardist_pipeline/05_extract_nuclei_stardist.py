#!/usr/bin/env python3
"""
extract_nuclei_v3.py — RCC Nuclear Morphology Pipeline v3

Key changes vs v2:
  - Segmentation: StarDist 2D_versatile_he (H&E-specific) replaces Cellpose cyto
  - Input:  percentile-normalised RGB (not inverted grayscale)
  - Filtering: area 100–2000 px² (was 20–5000); removes debris and vacuoles
  - Patch size: 512 px (was 300); more context per patch
  - Max patches: 2000 (was 1000); denser sampling
  - Tile order: shuffled before max_patches cutoff; removes spatial sampling bias
  - Overlays: disabled by default; use --save-overlays for QC samples

Feature columns are identical to v2 for downstream compatibility.

Usage:
    python extract_nuclei_v3.py --svs /path/to/slide.svs \
        --output-root /path/to/v3_reseg/results
"""

import os, sys, warnings, argparse, random
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import cv2
from PIL import Image
from tqdm import tqdm
from skimage import color, filters, morphology, exposure, measure
from skimage.color import rgb2hed, rgb2gray
from skimage.feature import graycomatrix, graycoprops
import openslide

# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════
PATCH_SIZE        = 512
TISSUE_MIN_FRAC   = 0.10    # minimum tissue fraction to process a patch
MAX_PATCHES       = 2000    # max tissue patches per slide
RANDOM_SEED       = 42

# StarDist parameters
PROB_THRESH       = 0.5     # detection sensitivity (calibrated)
NMS_THRESH        = 0.3     # overlap suppression

# Post-segmentation nucleus filters
AREA_MIN_PX       = 100     # ~11px diameter / ~2.8 um — removes debris & sub-nuclear specks
AREA_MAX_PX       = 2000    # ~50px diameter / ~12.6 um — removes vacuoles & clusters
MAX_MEAN_GRAY     = 0.85    # discard very bright (background) detections

EXTRACT_GLCM      = True
SAVE_OVERLAYS     = False   # set via --save-overlays flag; saves ~10 sample patches per slide

# ═══════════════════════════════════════════════
# FEATURE COLUMN DEFINITIONS  (identical to v2)
# ═══════════════════════════════════════════════
ORIGINAL_COLUMNS = [
    "slide", "patch_top_y", "patch_left_x",
    "centroid_x_in_patch", "centroid_y_in_patch",
    "centroid_x_abs", "centroid_y_abs",
    "nucleus_label", "area_px", "perimeter_px",
    "equivalent_diameter_px", "eccentricity", "solidity", "extent",
    "major_axis_px", "minor_axis_px", "orientation_rad", "circularity",
    "mean_gray", "median_gray", "std_gray",
    "mean_hematoxylin_OD", "std_hematoxylin_OD",
    "mean_R", "mean_G", "mean_B",
]

NEW_COLUMNS = [
    "convexity", "compactness",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
    "nucleolus_count", "largest_nucleolus_area_px",
    "nucleolus_to_nucleus_area_ratio", "max_nucleolus_OD",
    "nuclei_per_patch", "nuclear_density",
]

FEATURE_COLUMNS = ORIGINAL_COLUMNS + NEW_COLUMNS


# ═══════════════════════════════════════════════
# STARDIST MODEL  (loaded once per process)
# ═══════════════════════════════════════════════
_stardist_model = None

def _get_stardist_model():
    global _stardist_model
    if _stardist_model is None:
        from stardist.models import StarDist2D
        _stardist_model = StarDist2D.from_pretrained("2D_versatile_he")
    return _stardist_model


# ═══════════════════════════════════════════════
# WSI HELPERS
# ═══════════════════════════════════════════════
def open_wsi(path):
    return openslide.OpenSlide(path)


def tissue_mask_from_thumb(slide):
    W, H = slide.dimensions
    scale = max(1, max(W, H) / 4096)
    thumb = np.array(slide.get_thumbnail((int(W/scale), int(H/scale))).convert("RGB"))
    eq   = exposure.equalize_adapthist(thumb)
    hsv  = color.rgb2hsv(eq)
    sat  = filters.gaussian(hsv[..., 1], sigma=1.0) > 0.15
    gray = color.rgb2gray(eq)
    dark = gray < filters.threshold_otsu(gray)
    mask = morphology.remove_small_objects(sat & dark, 64)
    mask = morphology.remove_small_holes(mask, 64)
    mask = morphology.binary_closing(mask, morphology.disk(3))
    return mask.astype(np.uint8), scale


def collect_tissue_tiles(slide, mask, mask_scale, patch_size, seed):
    """Collect all tissue tile coordinates, then shuffle to remove spatial bias."""
    W, H = slide.dimensions
    tiles = []
    for y in range(0, H - patch_size, patch_size):
        for x in range(0, W - patch_size, patch_size):
            cx = x + patch_size // 2
            cy = y + patch_size // 2
            mx, my = int(cx / mask_scale), int(cy / mask_scale)
            if 0 <= my < mask.shape[0] and 0 <= mx < mask.shape[1] and mask[my, mx]:
                tiles.append((x, y))
    rng = random.Random(seed)
    rng.shuffle(tiles)
    return tiles


def read_tile_rgb(slide, x, y, patch_size):
    arr = np.array(slide.read_region((x, y), 0, (patch_size, patch_size)).convert("RGB"))
    return arr[..., :3]


def percent_tissue_in_tile(tile_rgb):
    g = color.rgb2gray(tile_rgb)
    thr = filters.threshold_otsu(g)
    return (g < thr).mean()


# ═══════════════════════════════════════════════
# SEGMENTATION  (StarDist)
# ═══════════════════════════════════════════════
def normalize_for_stardist(tile_rgb):
    """Percentile-normalise each RGB channel to [0,1] (StarDist convention)."""
    img = tile_rgb.astype(np.float32)
    out = np.empty_like(img)
    for c in range(3):
        lo, hi = np.percentile(img[..., c], [1, 99])
        out[..., c] = np.clip((img[..., c] - lo) / (hi - lo + 1e-8), 0, 1)
    return out


def segment_nuclei(tile_rgb):
    """Run StarDist and return integer label mask."""
    model = _get_stardist_model()
    img_norm = normalize_for_stardist(tile_rgb)
    labels, _ = model.predict_instances(
        img_norm,
        prob_thresh=PROB_THRESH,
        nms_thresh=NMS_THRESH,
    )
    return labels.astype(np.int32)


def filter_instances(labels, tile_rgb):
    """Keep only nuclei within the plausible area range and intensity range."""
    if labels.max() == 0:
        return labels
    g = rgb2gray(tile_rgb)
    keep = np.zeros_like(labels)
    for r in measure.regionprops(labels):
        if r.area < AREA_MIN_PX or r.area > AREA_MAX_PX:
            continue
        rr, cc = r.coords[:, 0], r.coords[:, 1]
        if g[rr, cc].mean() <= MAX_MEAN_GRAY:
            keep[rr, cc] = r.label
    # Re-label to consecutive integers
    return measure.label(keep > 0, connectivity=1)


# ═══════════════════════════════════════════════
# FEATURE HELPERS  (unchanged from v2)
# ═══════════════════════════════════════════════
def compute_glcm_features(gray_uint8, mask_bool):
    levels = 32
    quantized = (gray_uint8 // (256 // levels)).astype(np.uint8)
    quantized[~mask_bool] = 0
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(quantized, distances=[1], angles=angles,
                        levels=levels, symmetric=True, normed=True)
    return (
        float(graycoprops(glcm, "contrast").mean()),
        float(graycoprops(glcm, "homogeneity").mean()),
        float(graycoprops(glcm, "energy").mean()),
        float(graycoprops(glcm, "correlation").mean()),
    )


def detect_nucleoli(hed_h_crop, mask_bool):
    nucleus_area = mask_bool.sum()
    if nucleus_area == 0:
        return 0, 0.0, 0.0, 0.0
    h_vals = hed_h_crop[mask_bool]
    threshold = h_vals.mean() + 1.5 * h_vals.std(ddof=0)
    candidate = (hed_h_crop > threshold) & mask_bool
    if candidate.sum() == 0:
        return 0, 0.0, 0.0, 0.0
    nucleolus_labels = measure.label(candidate, connectivity=1)
    regions = measure.regionprops(nucleolus_labels)
    if not regions:
        return 0, 0.0, 0.0, 0.0
    areas = [r.area for r in regions]
    ratio = float(sum(areas)) / float(nucleus_area)
    max_od = float(hed_h_crop[nucleolus_labels > 0].max())
    return len(regions), float(max(areas)), ratio, max_od


# ═══════════════════════════════════════════════
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════
def extract_features(labels, tile_rgb, slide_id, x0, y0, nuclei_count, patch_area):
    gray      = rgb2gray(tile_rgb)
    gray_u8   = (gray * 255).astype(np.uint8)
    hed       = rgb2hed(tile_rgb)
    hed_h     = hed[..., 0]
    nuclear_density = float(nuclei_count) / float(patch_area) if patch_area > 0 else 0.0

    rows = []
    for r in measure.regionprops(labels, intensity_image=gray):
        if r.area <= 0:
            continue

        area  = float(r.area)
        perim = float(r.perimeter) if r.perimeter else 0.0
        eq_d  = float(r.equivalent_diameter)
        ecc   = float(r.eccentricity)
        sol   = float(r.solidity) if r.solidity is not None else float("nan")
        ext   = float(r.extent)
        maj   = float(r.major_axis_length)
        minr  = float(r.minor_axis_length)
        ori   = float(r.orientation)
        circ  = float(4.0 * np.pi * area / (perim ** 2)) if perim > 0 else float("nan")
        cy, cx = r.centroid
        abs_x, abs_y = x0 + cx, y0 + cy

        rr, cc  = r.coords[:, 0], r.coords[:, 1]
        gvals   = gray[rr, cc]
        hvals   = hed_h[rr, cc]

        original = [
            slide_id, int(y0), int(x0), float(cx), float(cy),
            float(abs_x), float(abs_y), int(r.label),
            area, perim, eq_d, ecc, sol, ext, maj, minr, ori, circ,
            float(gvals.mean()), float(np.median(gvals)), float(gvals.std(ddof=0)),
            float(hvals.mean()), float(hvals.std(ddof=0)),
            float(tile_rgb[rr, cc, 0].mean()),
            float(tile_rgb[rr, cc, 1].mean()),
            float(tile_rgb[rr, cc, 2].mean()),
        ]

        convex_area  = float(r.convex_area) if hasattr(r, "convex_area") else float(r.area_convex)
        convexity    = convex_area / area if area > 0 else float("nan")
        compactness  = (perim ** 2) / (4.0 * np.pi * area) if area > 0 and perim > 0 else float("nan")

        if EXTRACT_GLCM:
            bbox      = r.bbox
            gray_crop = gray_u8[bbox[0]:bbox[2], bbox[1]:bbox[3]]
            mask_crop = (labels[bbox[0]:bbox[2], bbox[1]:bbox[3]] == r.label)
            try:
                glcm_c, glcm_h, glcm_e, glcm_cor = compute_glcm_features(gray_crop, mask_crop)
            except Exception:
                glcm_c, glcm_h, glcm_e, glcm_cor = (float("nan"),) * 4
        else:
            glcm_c, glcm_h, glcm_e, glcm_cor = (float("nan"),) * 4

        bbox      = r.bbox
        hed_crop  = hed_h[bbox[0]:bbox[2], bbox[1]:bbox[3]]
        mask_crop = (labels[bbox[0]:bbox[2], bbox[1]:bbox[3]] == r.label)
        try:
            nuc_count, nuc_largest, nuc_ratio, nuc_max_od = detect_nucleoli(hed_crop, mask_crop)
        except Exception:
            nuc_count, nuc_largest, nuc_ratio, nuc_max_od = 0, 0.0, 0.0, 0.0

        new = [
            convexity, compactness,
            glcm_c, glcm_h, glcm_e, glcm_cor,
            nuc_count, nuc_largest, nuc_ratio, nuc_max_od,
            nuclei_count, nuclear_density,
        ]

        rows.append(original + new)
    return rows


# ═══════════════════════════════════════════════
# CSV I/O
# ═══════════════════════════════════════════════
def append_rows_to_csv(rows, csv_path):
    if not rows:
        return
    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    write_header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode="a" if not write_header else "w",
              header=write_header, index=False)


# ═══════════════════════════════════════════════
# MAIN SLIDE PROCESSING
# ═══════════════════════════════════════════════
def process_slide(svs_path, out_root, max_patches, save_overlays):
    slide_id   = Path(svs_path).name
    slide_stub = Path(slide_id).stem
    slide_out  = Path(out_root) / slide_stub
    csv_dir    = slide_out / "csv"
    csv_path   = csv_dir / f"{slide_stub}_Nuclear_Features_v3.csv"

    # Resume: skip if CSV already exists and non-empty
    if csv_path.exists() and csv_path.stat().st_size > 0:
        print(f"[SKIP] {slide_stub} (CSV exists)")
        return

    csv_dir.mkdir(parents=True, exist_ok=True)
    if save_overlays:
        (slide_out / "overlays").mkdir(parents=True, exist_ok=True)

    print(f"\n=== Processing {slide_stub} ===")
    slide = open_wsi(svs_path)
    mask, scale = tissue_mask_from_thumb(slide)

    tiles = collect_tissue_tiles(slide, mask, scale, PATCH_SIZE, RANDOM_SEED)
    print(f"  {len(tiles)} candidate tissue tiles (max {max_patches})")

    saved         = 0
    buffer        = []
    overlay_count = 0
    MAX_OVERLAYS  = 10  # save at most 10 overlays per slide when enabled
    pbar = tqdm(total=min(len(tiles), max_patches), desc=slide_stub)

    for (x, y) in tiles:
        if saved >= max_patches:
            break

        tile = read_tile_rgb(slide, x, y, PATCH_SIZE)
        if percent_tissue_in_tile(tile) < TISSUE_MIN_FRAC:
            continue

        try:
            labels = segment_nuclei(tile)
            labels = filter_instances(labels, tile)
        except Exception as e:
            print(f"  [WARN] segmentation failed at ({x},{y}): {e}")
            continue

        if labels.max() == 0:
            saved += 1
            pbar.update(1)
            continue

        nuclei_count = labels.max()
        rows = extract_features(labels, tile, slide_id, x, y,
                                nuclei_count, PATCH_SIZE * PATCH_SIZE)
        if rows:
            buffer.extend(rows)

        # Optional overlay (first MAX_OVERLAYS patches only)
        if save_overlays and overlay_count < MAX_OVERLAYS:
            overlay_dir = slide_out / "overlays"
            vis = tile.copy()
            for r in measure.regionprops(labels):
                m = (labels == r.label).astype(np.uint8)
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, (0, 230, 150), 1)
            Image.fromarray(vis).save(
                overlay_dir / f"{slide_stub}_y{y:08d}_x{x:08d}.jpg", quality=90
            )
            overlay_count += 1

        saved += 1
        pbar.update(1)

        if len(buffer) >= 5000:
            append_rows_to_csv(buffer, csv_path)
            buffer = []

    pbar.close()

    if buffer:
        append_rows_to_csv(buffer, csv_path)

    total_nuclei = sum(1 for _ in open(csv_path)) - 1 if csv_path.exists() else 0
    print(f"[DONE] {slide_stub}: patches={saved}, nuclei={total_nuclei:,}, csv={csv_path}")
    slide.close()


# ═══════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RCC Nuclear Morphology v3 — StarDist")
    ap.add_argument("--svs",           required=True,  help="Path to .svs file")
    ap.add_argument("--output-root",   required=True,  help="Root output directory")
    ap.add_argument("--max-patches",   type=int, default=MAX_PATCHES)
    ap.add_argument("--no-glcm",       action="store_true", help="Skip GLCM (faster)")
    ap.add_argument("--save-overlays", action="store_true", help="Save sample overlay JPEGs")
    args = ap.parse_args()

    if args.no_glcm:
        EXTRACT_GLCM = False
    if args.save_overlays:
        SAVE_OVERLAYS = True

    process_slide(args.svs, args.output_root, args.max_patches, SAVE_OVERLAYS)
