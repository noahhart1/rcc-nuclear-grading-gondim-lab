# =========================
# RCC Nuclear Segmentation Pipeline for LARCC
# Optimized for batch processing with time limits
# =========================

import os, warnings, glob, sys
from pathlib import Path
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", message=".*channels deprecated.*")
warnings.filterwarnings("ignore", message=".*only the first 3 channels will be used.*")

# =========================
# CONFIG
# =========================
ROOT_SVS_DIR = "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only"
OUTPUT_ROOT = "/mnt/lab/digitalpathology/noah_kidney_nuclei/results"

PATCH_SIZE = 300
TISSUE_MIN_FRACTION = 0.05
MAX_PATCHES = 1000   # Limit processing to 1000 patches per slide
SEG_BACKEND = "cellpose"

# =========================
# DEPENDENCIES
# =========================
import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2
from skimage import color, filters, morphology, exposure, measure
import openslide
import pandas as pd
from skimage.color import rgb2hed

# =========================
# WSI FUNCTIONS
# =========================
def open_wsi(path):
    return openslide.OpenSlide(path)

def wsi_thumbnail(slide, max_dim=4096):
    W, H = slide.dimensions
    scale = max(1, max(W, H) / max_dim)
    thumb = slide.get_thumbnail((int(W/scale), int(H/scale))).convert("RGB")
    return np.array(thumb), scale

def tissue_mask_from_thumb(thumb_rgb):
    eq = exposure.equalize_adapthist(thumb_rgb)
    hsv = color.rgb2hsv(eq)
    s = filters.gaussian(hsv[...,1], sigma=1.0)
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
            cx = min(x + patch_size//2, W-1)
            cy = min(y + patch_size//2, H-1)
            mx, my = int(cx/mask_scale), int(cy/mask_scale)
            if 0 <= my < mask.shape[0] and 0 <= mx < mask.shape[1] and mask[my, mx] > 0:
                yield (x, y, min(patch_size, W-x), min(patch_size, H-y))

def read_tile_rgb(slide, x, y, w, h):
    arr = np.array(slide.read_region((x, y), 0, (w, h)).convert("RGB"))
    return arr[..., :3]

def percent_tissue_in_tile(tile_rgb):
    gray = color.rgb2gray(tile_rgb)
    thr = filters.threshold_otsu(gray)
    tissue = (gray < thr).astype(np.uint8)
    return tissue.mean()

# =========================
# SEGMENTATION FUNCTIONS
# =========================
def _segment_with_cellpose(img_rgb):
    from skimage import color, util
    from cellpose import models as _cp_models
    CellposeClass = getattr(_cp_models, "Cellpose", None) or getattr(_cp_models, "CellposeModel", None)
    if CellposeClass is None:
        raise AttributeError("Cellpose not available")
    model = getattr(_segment_with_cellpose, "_cached", None)
    if model is None:
        try:
            use_gpu = _cp_models.use_gpu()
        except Exception:
            use_gpu = False
        model = CellposeClass(gpu=use_gpu, model_type="nuclei")
        _segment_with_cellpose._cached = model
    img = util.img_as_ubyte(color.rgb2gray(img_rgb))
    res = model.eval(img, diameter=None, channels=[0, 0], invert=True,
                     cellprob_threshold=0.1, flow_threshold=0.4)
    masks = res[0] if isinstance(res, tuple) else res
    return masks

def _segment_with_stardist(img_rgb):
    from stardist.models import StarDist2D
    from csbdeep.utils import normalize
    model = getattr(_segment_with_stardist, "_cached", None)
    if model is None:
        model = StarDist2D.from_pretrained("2D_versatile_he")
        _segment_with_stardist._cached = model
    labels, _ = model.predict_instances(normalize(img_rgb, 1, 99.8, axis=(0,1)))
    return labels

def segment_nuclei(img_rgb, backend="cellpose"):
    if backend.lower() == "cellpose":
        return _segment_with_cellpose(img_rgb)
    elif backend.lower() == "stardist":
        return _segment_with_stardist(img_rgb)
    else:
        raise ValueError("backend must be 'cellpose' or 'stardist'")

def filter_instances(labels, img_rgb, min_area_px=20, max_area_px=5000, max_mean_gray=0.75):
    if labels.max() == 0:
        return labels
    gray = color.rgb2gray(img_rgb)
    keep = np.zeros_like(labels, dtype=np.uint8)
    for r in measure.regionprops(labels):
        if r.area < min_area_px or r.area > max_area_px:
            continue
        rr, cc = tuple(np.array(r.coords).T)
        if gray[rr, cc].mean() <= max_mean_gray:
            keep[rr, cc] = 255
    return measure.label(keep > 0, connectivity=1)

def draw_contours_from_labels(img_rgb, labels, thickness=2):
    out_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    for r in measure.regionprops(labels):
        m = (labels == r.label).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if len(c) < 4:
                continue
            eps = 0.002 * cv2.arcLength(c, True)
            c2 = cv2.approxPolyDP(c, eps, True)
            cv2.polylines(out_bgr, [c2], isClosed=True, color=(0, 255, 255), thickness=thickness)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

# =========================
# FEATURE EXTRACTION → CSV
# =========================
FEATURE_COLUMNS = [
    "slide", "patch_top_y", "patch_left_x", "centroid_x_in_patch", "centroid_y_in_patch",
    "centroid_x_abs", "centroid_y_abs", "nucleus_label", "area_px", "perimeter_px",
    "equivalent_diameter_px", "eccentricity", "solidity", "extent", "major_axis_px",
    "minor_axis_px", "orientation_rad", "circularity", "mean_gray", "median_gray",
    "std_gray", "mean_hematoxylin_OD", "std_hematoxylin_OD", "mean_R", "mean_G", "mean_B"
]

# =========================
# CORE PIPELINE
# =========================
def process_one_slide(svs_path, output_root):
    slide_start_time = time.time()
    print("\n=========================")
    print(f"Processing slide: {svs_path}")
    print("=========================")

    slide_id = os.path.basename(svs_path)
    slide_stem = Path(slide_id).stem
    slide_out_dir = os.path.join(output_root, slide_stem)
    
    # Create subdirectories as per requirements
    patches_dir = os.path.join(slide_out_dir, "patches_w_outlines")
    csv_dir = os.path.join(slide_out_dir, "csv")
    Path(patches_dir).mkdir(parents=True, exist_ok=True)
    Path(csv_dir).mkdir(parents=True, exist_ok=True)

    csv_path = os.path.join(csv_dir, f"{slide_stem}_Nuclear_Features.csv")
    
    # Check if already processed
    if os.path.exists(csv_path):
        print(f"SKIPPING: {slide_stem} - already processed (CSV exists)")
        return csv_path, True

    all_rows = []

    try:
        slide = open_wsi(svs_path)
        thumb, scale = wsi_thumbnail(slide)
        mask = tissue_mask_from_thumb(thumb)

        tiles_iter = list(iter_level0_tiles(slide, mask, mask_scale=scale, patch_size=PATCH_SIZE))
        saved = skipped = 0
        pbar = tqdm(total=len(tiles_iter), desc=f"{slide_stem}: segmenting ({SEG_BACKEND})")

        for (x, y, w, h) in tiles_iter:
            if MAX_PATCHES is not None and saved >= MAX_PATCHES:
                break

            tile = read_tile_rgb(slide, x, y, w, h)
            if percent_tissue_in_tile(tile) < TISSUE_MIN_FRACTION:
                skipped += 1
                pbar.update(1)
                continue

            try:
                labels = segment_nuclei(tile, backend=SEG_BACKEND)
            except Exception as e:
                print(f"Cellpose failed, trying StarDist: {e}")
                try:
                    labels = segment_nuclei(tile, backend="stardist")
                except Exception as e2:
                    print(f"StarDist also failed: {e2}")
                    pbar.update(1)
                    continue

            labels = filter_instances(labels, tile)
            if labels.max() == 0:
                pbar.update(1)
                continue

            gray = color.rgb2gray(tile)
            hed = rgb2hed(tile)
            for r in measure.regionprops(labels, intensity_image=gray):
                if r.area <= 0:
                    continue
                area = float(r.area)
                perim = float(r.perimeter) if r.perimeter else 0.0
                eq_d = float(r.equivalent_diameter)
                ecc  = float(r.eccentricity)
                sol  = float(r.solidity) if r.solidity is not None else float('nan')
                ext  = float(r.extent)
                maj  = float(r.major_axis_length)
                minr = float(r.minor_axis_length)
                ori  = float(r.orientation)
                circ = float(4.0 * np.pi * area / (perim**2)) if perim > 0 else float('nan')
                cy, cx = r.centroid
                abs_x = x + cx
                abs_y = y + cy
                rr, cc = tuple(np.array(r.coords).T)
                gray_vals = gray[rr, cc]
                mean_g = float(gray_vals.mean())
                med_g  = float(np.median(gray_vals))
                std_g  = float(gray_vals.std(ddof=0))
                h_vals = hed[rr, cc, 0]
                mean_h = float(h_vals.mean())
                std_h  = float(h_vals.std(ddof=0))
                R = float(tile[rr, cc, 0].mean())
                G = float(tile[rr, cc, 1].mean())
                B = float(tile[rr, cc, 2].mean())
                all_rows.append((slide_id, int(y), int(x), float(cx), float(cy), float(abs_x), float(abs_y),
                                 int(r.label), area, perim, eq_d, ecc, sol, ext, maj, minr, ori, circ,
                                 mean_g, med_g, std_g, mean_h, std_h, R, G, B))

            overlay = draw_contours_from_labels(tile, labels, thickness=2)
            out_name = f"{slide_stem}_y{y:08d}_x{x:08d}.jpg"
            Image.fromarray(overlay).save(os.path.join(patches_dir, out_name), quality=92)
            saved += 1
            pbar.update(1)

        pbar.close()
        slide.close()

        if all_rows:
            df = pd.DataFrame(all_rows, columns=FEATURE_COLUMNS)
            df.to_csv(csv_path, index=False)

        elapsed = time.time() - slide_start_time
        print(f"Done {slide_stem}. Saved overlays: {saved} | Skipped: {skipped}")
        print(f"Processing time: {elapsed/60:.1f} minutes")
        print(f"CSV saved at: {csv_path}")
        
        return csv_path, False
        
    except Exception as e:
        print(f"ERROR processing {slide_stem}: {e}")
        import traceback
        traceback.print_exc()
        return None, False

# =========================
# MAIN - Processes a chunk of files
# =========================
def main():
    job_start_time = time.time()
    
    if len(sys.argv) < 3:
        print("Usage: python nuclear_segmentation.py <start_index> <end_index>")
        print("Or: python nuclear_segmentation.py <svs_file_path>")
        sys.exit(1)
    
    Path(OUTPUT_ROOT).mkdir(parents=True, exist_ok=True)
    
    # Get all SVS files
    all_svs_files = sorted(glob.glob(os.path.join(ROOT_SVS_DIR, "*.svs")))
    print(f"Total SVS files available: {len(all_svs_files)}")
    
    # Check if single file or range
    if len(sys.argv) == 2 and sys.argv[1].endswith('.svs'):
        # Single file mode
        svs_files = [sys.argv[1]]
        print(f"Processing single file: {sys.argv[1]}")
    else:
        # Range mode
        start_idx = int(sys.argv[1])
        end_idx = int(sys.argv[2])
        svs_files = all_svs_files[start_idx:end_idx]
        print(f"Processing files {start_idx} to {end_idx-1} ({len(svs_files)} files)")
    
    print(f"Output directory: {OUTPUT_ROOT}")
    print("="*50)
    
    processed = 0
    skipped = 0
    failed = 0
    
    for i, svs_path in enumerate(svs_files, 1):
        print(f"\n[{i}/{len(svs_files)}] Starting: {os.path.basename(svs_path)}")
        result, was_skipped = process_one_slide(svs_path, OUTPUT_ROOT)
        
        if result and was_skipped:
            skipped += 1
        elif result:
            processed += 1
        else:
            failed += 1
    
    total_time = time.time() - job_start_time
    print("\n" + "="*50)
    print("JOB SUMMARY")
    print("="*50)
    print(f"Total files in batch: {len(svs_files)}")
    print(f"Successfully processed: {processed}")
    print(f"Skipped (already done): {skipped}")
    print(f"Failed: {failed}")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Average time per slide: {total_time/len(svs_files)/60:.1f} minutes")
    print("="*50)

if __name__ == "__main__":
    main()
