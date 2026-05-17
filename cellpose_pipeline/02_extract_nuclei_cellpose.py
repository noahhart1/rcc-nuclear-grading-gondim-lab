#!/usr/bin/env python3
"""
large_scale_script_v2.py — RCC Nuclear Morphology Pipeline v2

Processes a single SVS slide: segments nuclei with Cellpose, extracts the
original 26 handcrafted features plus new shape, GLCM texture, nucleolus,
and local-density features.

Usage (CLI):
    python large_scale_script_v2.py --svs /path/to/slide.svs \
        --output-root /path/to/results --max-patches 1000

New features added over v1:
  Shape:    convexity, compactness
  GLCM:    glcm_contrast, glcm_homogeneity, glcm_energy, glcm_correlation
  Nucleolus: nucleolus_count, largest_nucleolus_area_px,
             nucleolus_to_nucleus_area_ratio, max_nucleolus_OD
  Density: nuclei_per_patch, nuclear_density
"""

import os, sys, warnings, argparse
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", message=".*channels deprecated.*")
warnings.filterwarnings("ignore", message=".*only the first 3 channels will be used.*")
warnings.filterwarnings("ignore", message=".*model_type argument.*")
warnings.filterwarnings("ignore", message=".*deprecated.*")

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
PATCH_SIZE = 300
TISSUE_MIN_FRACTION = 0.05
MAX_PATCHES = 1000
EXTRACT_GLCM = True          # set False to skip GLCM (saves time)

AREA_MIN_PX = 20
AREA_MAX_PX = 5000
MAX_MEAN_GRAY = 0.75

# ═══════════════════════════════════════════════
# FEATURE COLUMN DEFINITIONS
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
    # shape
    "convexity", "compactness",
    # GLCM texture
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
    # nucleolus
    "nucleolus_count", "largest_nucleolus_area_px",
    "nucleolus_to_nucleus_area_ratio", "max_nucleolus_OD",
    # density (patch-level, assigned per nucleus)
    "nuclei_per_patch", "nuclear_density",
]

FEATURE_COLUMNS = ORIGINAL_COLUMNS + NEW_COLUMNS


# ═══════════════════════════════════════════════
# WSI HELPERS  (unchanged from v1)
# ═══════════════════════════════════════════════
def open_wsi(path):
    return openslide.OpenSlide(path)


def wsi_thumbnail(slide, max_dim=4096):
    W, H = slide.dimensions
    scale = max(1, max(W, H) / max_dim)
    thumb = slide.get_thumbnail((int(W / scale), int(H / scale))).convert("RGB")
    return np.array(thumb), scale


def tissue_mask_from_thumb(thumb_rgb):
    eq = exposure.equalize_adapthist(thumb_rgb)
    hsv = color.rgb2hsv(eq)
    s = filters.gaussian(hsv[..., 1], sigma=1.0)
    mask_sat = s > 0.15
    gray = color.rgb2gray(eq)
    thr = filters.threshold_otsu(gray)
    mask_gray = gray < thr
    mask = mask_sat & mask_gray
    mask = morphology.remove_small_objects(mask, 64)
    mask = morphology.remove_small_holes(mask, 64)
    mask = morphology.binary_closing(mask, morphology.disk(3))
    return mask.astype(np.uint8)


def iter_level0_tiles(slide, mask, mask_scale, patch_size=300):
    W, H = slide.dimensions
    for y in range(0, H, patch_size):
        for x in range(0, W, patch_size):
            cx = min(x + patch_size // 2, W - 1)
            cy = min(y + patch_size // 2, H - 1)
            mx, my = int(cx / mask_scale), int(cy / mask_scale)
            if 0 <= my < mask.shape[0] and 0 <= mx < mask.shape[1] and mask[my, mx] > 0:
                yield (x, y, min(patch_size, W - x), min(patch_size, H - y))


def read_tile_rgb(slide, x, y, w, h):
    arr = np.array(slide.read_region((x, y), 0, (w, h)).convert("RGB"))
    return arr[..., :3]


def percent_tissue_in_tile(tile_rgb):
    g = color.rgb2gray(tile_rgb)
    thr = filters.threshold_otsu(g)
    return (g < thr).mean()


# ═══════════════════════════════════════════════
# SEGMENTATION  (Cellpose, cached)
# ═══════════════════════════════════════════════
_cellpose_model = None


def _get_cellpose_model():
    global _cellpose_model
    if _cellpose_model is None:
        from cellpose import models as _cp_models
        CellposeClass = (
            getattr(_cp_models, "Cellpose", None)
            or getattr(_cp_models, "CellposeModel", None)
        )
        if CellposeClass is None:
            raise RuntimeError("Cannot find Cellpose model class")
        try:
            use_gpu = _cp_models.use_gpu()
        except Exception:
            use_gpu = True
        _cellpose_model = CellposeClass(gpu=use_gpu)
    return _cellpose_model


def segment_nuclei(img_rgb):
    from skimage import util as _util
    model = _get_cellpose_model()
    img = _util.img_as_ubyte(rgb2gray(img_rgb))
    res = model.eval(
        img, diameter=None, invert=True,
        cellprob_threshold=0.1, flow_threshold=0.4,
    )
    return res[0] if isinstance(res, tuple) else res


def filter_instances(labels, img_rgb):
    if labels.max() == 0:
        return labels
    g = rgb2gray(img_rgb)
    keep = np.zeros_like(labels, dtype=np.uint8)
    for r in measure.regionprops(labels):
        if r.area < AREA_MIN_PX or r.area > AREA_MAX_PX:
            continue
        rr, cc = r.coords[:, 0], r.coords[:, 1]
        if g[rr, cc].mean() <= MAX_MEAN_GRAY:
            keep[rr, cc] = 255
    return measure.label(keep > 0, connectivity=1)


# ═══════════════════════════════════════════════
# OVERLAY
# ═══════════════════════════════════════════════
def draw_contours(img_rgb, labels, thickness=2):
    out_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    for r in measure.regionprops(labels):
        m = (labels == r.label).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if len(c) < 4:
                continue
            eps = 0.002 * cv2.arcLength(c, True)
            c2 = cv2.approxPolyDP(c, eps, True)
            cv2.polylines(out_bgr, [c2], True, (0, 255, 255), thickness)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


# ═══════════════════════════════════════════════
# NEW FEATURE HELPERS
# ═══════════════════════════════════════════════
def compute_glcm_features(gray_uint8, mask_bool):
    """Compute GLCM texture features for a masked nucleus region.
    gray_uint8: bounding-box crop, uint8 [0,255].
    mask_bool:  same-shape boolean mask (True = nucleus pixel).
    Returns (contrast, homogeneity, energy, correlation).
    """
    # Quantize to 32 levels for speed
    levels = 32
    quantized = (gray_uint8 // (256 // levels)).astype(np.uint8)
    # Set background pixels to 0 and exclude from GLCM via masking
    quantized[~mask_bool] = 0

    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        quantized, distances=[1], angles=angles,
        levels=levels, symmetric=True, normed=True,
    )
    contrast = graycoprops(glcm, "contrast").mean()
    homogeneity = graycoprops(glcm, "homogeneity").mean()
    energy = graycoprops(glcm, "energy").mean()
    correlation = graycoprops(glcm, "correlation").mean()
    return float(contrast), float(homogeneity), float(energy), float(correlation)


def detect_nucleoli(hed_h_crop, mask_bool):
    """Detect nucleoli as hematoxylin-OD hotspots within a nucleus mask.
    hed_h_crop: hematoxylin channel (float) for the bounding-box crop.
    mask_bool:  same-shape boolean mask (True = nucleus pixel).
    Returns (count, largest_area, ratio, max_od).
    """
    nucleus_area = mask_bool.sum()
    if nucleus_area == 0:
        return 0, 0.0, 0.0, 0.0

    h_vals = hed_h_crop[mask_bool]
    mean_h = h_vals.mean()
    std_h = h_vals.std(ddof=0)
    threshold = mean_h + 1.5 * std_h

    # Candidate nucleolus pixels: above threshold AND inside nucleus
    candidate = (hed_h_crop > threshold) & mask_bool
    if candidate.sum() == 0:
        return 0, 0.0, 0.0, 0.0

    nucleolus_labels = measure.label(candidate, connectivity=1)
    regions = measure.regionprops(nucleolus_labels)
    if len(regions) == 0:
        return 0, 0.0, 0.0, 0.0

    count = len(regions)
    areas = [r.area for r in regions]
    largest_area = float(max(areas))
    total_nucleolus_area = float(sum(areas))
    ratio = total_nucleolus_area / float(nucleus_area)

    # Max OD among nucleolus pixels
    max_od = float(hed_h_crop[nucleolus_labels > 0].max())

    return count, largest_area, ratio, max_od


# ═══════════════════════════════════════════════
# FEATURE EXTRACTION  (original 26 + new)
# ═══════════════════════════════════════════════
def extract_features(labels, tile_rgb, slide_id, x0, y0, nuclei_count, patch_area):
    """Extract all features for every nucleus in this tile.
    Returns list of tuples, one per nucleus, matching FEATURE_COLUMNS.
    """
    gray = rgb2gray(tile_rgb)                 # float [0,1]
    gray_uint8 = (gray * 255).astype(np.uint8)
    hed = rgb2hed(tile_rgb)
    hed_h = hed[..., 0]                       # hematoxylin channel (float)

    # Patch-level density features
    nuclear_density = float(nuclei_count) / float(patch_area) if patch_area > 0 else 0.0

    rows = []
    for r in measure.regionprops(labels, intensity_image=gray):
        if r.area <= 0:
            continue

        area = float(r.area)
        perim = float(r.perimeter) if r.perimeter else 0.0
        eq_d = float(r.equivalent_diameter)
        ecc = float(r.eccentricity)
        sol = float(r.solidity) if r.solidity is not None else float("nan")
        ext = float(r.extent)
        maj = float(r.major_axis_length)
        minr = float(r.minor_axis_length)
        ori = float(r.orientation)
        circ = float(4.0 * np.pi * area / (perim ** 2)) if perim > 0 else float("nan")
        cy, cx = r.centroid
        abs_x, abs_y = x0 + cx, y0 + cy

        rr, cc = r.coords[:, 0], r.coords[:, 1]
        gvals = gray[rr, cc]
        hvals = hed_h[rr, cc]

        # --- Original 26 features ---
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

        # --- Shape features ---
        convex_area = float(r.convex_area) if hasattr(r, "convex_area") else float(r.area_convex)
        convexity = convex_area / area if area > 0 else float("nan")
        compactness = (perim ** 2) / (4.0 * np.pi * area) if area > 0 and perim > 0 else float("nan")

        # --- GLCM texture features ---
        if EXTRACT_GLCM:
            bbox = r.bbox  # (min_row, min_col, max_row, max_col)
            gray_crop = gray_uint8[bbox[0]:bbox[2], bbox[1]:bbox[3]]
            mask_crop = (labels[bbox[0]:bbox[2], bbox[1]:bbox[3]] == r.label)
            try:
                glcm_c, glcm_h, glcm_e, glcm_cor = compute_glcm_features(gray_crop, mask_crop)
            except Exception:
                glcm_c, glcm_h, glcm_e, glcm_cor = (float("nan"),) * 4
        else:
            glcm_c, glcm_h, glcm_e, glcm_cor = (float("nan"),) * 4

        # --- Nucleolus detection ---
        bbox = r.bbox
        hed_h_crop = hed_h[bbox[0]:bbox[2], bbox[1]:bbox[3]]
        mask_crop = (labels[bbox[0]:bbox[2], bbox[1]:bbox[3]] == r.label)
        try:
            nuc_count, nuc_largest, nuc_ratio, nuc_max_od = detect_nucleoli(hed_h_crop, mask_crop)
        except Exception:
            nuc_count, nuc_largest, nuc_ratio, nuc_max_od = 0, 0.0, 0.0, 0.0

        # --- Density (patch-level) ---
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
def process_slide(svs_path, out_root, max_patches):
    slide_id = Path(svs_path).name
    slide_stub = Path(slide_id).stem
    slide_out_dir = Path(out_root) / slide_stub
    csv_dir = slide_out_dir / "csv"
    overlay_dir = slide_out_dir / "patches_w_outlines"
    csv_path = csv_dir / f"{slide_stub}_Nuclear_Features_v2.csv"

    # Resume: skip if CSV already exists and is non-empty
    if csv_path.exists() and csv_path.stat().st_size > 0:
        print(f"[SKIP] {slide_stub} (CSV exists)")
        return

    csv_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Processing {slide_stub} ===")
    slide = open_wsi(svs_path)
    thumb, scale = wsi_thumbnail(slide)
    mask = tissue_mask_from_thumb(thumb)

    tiles = list(iter_level0_tiles(slide, mask, mask_scale=scale, patch_size=PATCH_SIZE))
    saved = 0
    all_rows_buffer = []
    pbar = tqdm(total=len(tiles), desc=f"{slide_stub}: tiles")

    for (x, y, w, h) in tiles:
        if max_patches is not None and saved >= max_patches:
            break
        tile = read_tile_rgb(slide, x, y, w, h)
        if percent_tissue_in_tile(tile) < TISSUE_MIN_FRACTION:
            pbar.update(1)
            continue

        labels = segment_nuclei(tile)
        labels = filter_instances(labels, tile)
        if labels.max() == 0:
            pbar.update(1)
            continue

        nuclei_count = labels.max()
        patch_area = w * h

        rows = extract_features(labels, tile, slide_id, x, y, nuclei_count, patch_area)
        if rows:
            all_rows_buffer.extend(rows)

        # Save overlay
        overlay = draw_contours(tile, labels, thickness=2)
        out_name = f"{slide_stub}_y{y:08d}_x{x:08d}.jpg"
        Image.fromarray(overlay).save(overlay_dir / out_name, quality=92)

        saved += 1
        pbar.update(1)

        # Periodic flush to avoid losing progress
        if len(all_rows_buffer) >= 2000:
            append_rows_to_csv(all_rows_buffer, csv_path)
            all_rows_buffer = []

    pbar.close()

    # Final flush
    if all_rows_buffer:
        append_rows_to_csv(all_rows_buffer, csv_path)

    print(f"[DONE] {slide_stub}: overlays={saved}, csv={csv_path}")


# ═══════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RCC Nuclear Morphology v2")
    ap.add_argument("--svs", required=True, help="Path to .svs file")
    ap.add_argument("--output-root", required=True, help="Root output directory")
    ap.add_argument("--max-patches", type=int, default=MAX_PATCHES,
                    help=f"Max patches per slide (default {MAX_PATCHES})")
    ap.add_argument("--no-glcm", action="store_true",
                    help="Disable GLCM texture extraction (faster)")
    args = ap.parse_args()

    if args.no_glcm:
        EXTRACT_GLCM = False

    process_slide(args.svs, args.output_root, args.max_patches)
