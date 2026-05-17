import os, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from cellpose import models
from skimage import measure, color, exposure, filters
from skimage.color import rgb2gray, rgb2hed
from PIL import Image, ImageDraw

warnings.filterwarnings("ignore")

# =======================
# Parameters
# =======================
AREA_MIN, AREA_MAX   = 25, 4500
MAX_MEAN_GRAY        = 0.72
CELLPOSE_DIAMETER    = 28
TISSUE_MIN_FRACTION  = 0.05

FEATURE_COLUMNS = [
    "slide","patch_top_y","patch_left_x","centroid_x_in_patch","centroid_y_in_patch",
    "centroid_x_abs","centroid_y_abs","nucleus_label","area_px","perimeter_px",
    "equivalent_diameter_px","eccentricity","solidity","extent","major_axis_px",
    "minor_axis_px","orientation_rad","circularity","mean_gray","median_gray",
    "std_gray","mean_hematoxylin_OD","std_hematoxylin_OD","mean_R","mean_G","mean_B"
]

# -----------------------
# Utilities
# -----------------------
def percent_tissue(tile_rgb):
    eq  = exposure.equalize_adapthist(tile_rgb)
    gry = color.rgb2gray(eq)
    thr = filters.threshold_otsu(gry)
    return (gry < thr).mean()

def run_cellpose(img_rgb):
    gpu = models.use_gpu()
    model = models.Cellpose(gpu=gpu, model_type="nuclei")
    masks, *_ = model.eval(img_rgb, diameter=CELLPOSE_DIAMETER, channels=[0,0])
    return masks

def filter_instances(labels, img_rgb):
    gry = rgb2gray(img_rgb)
    keep = np.zeros_like(labels, dtype=np.uint8)
    for r in measure.regionprops(labels):
        region = (labels == r.label)
        area = region.sum()
        if AREA_MIN <= area <= AREA_MAX and gry[region].mean() <= MAX_MEAN_GRAY:
            keep[region] = 255
    return measure.label(keep > 0, connectivity=1)

def draw_overlay(img_rgb, labels):
    pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil)
    for lab in np.unique(labels):
        if lab == 0: continue
        mask = (labels == lab).astype(np.uint8)
        for c in measure.find_contours(mask, 0.5):
            if len(c) < 5: continue
            xy = [(float(col), float(row)) for row, col in c]
            draw.line(xy, fill=(255,255,0), width=2)
    return pil

def extract_features(labels, img_rgb, slide_id, x0, y0):
    rows, gry, hed = [], rgb2gray(img_rgb), rgb2hed(img_rgb)
    for r in measure.regionprops(labels, intensity_image=gry):
        cy, cx = r.centroid
        abs_x, abs_y = x0+cx, y0+cy
        gry_vals = gry[r.coords[:,0], r.coords[:,1]]
        h_vals  = hed[r.coords[:,0], r.coords[:,1], 0]
        rows.append((
            slide_id, int(y0), int(x0), float(cx), float(cy),
            float(abs_x), float(abs_y), int(r.label), float(r.area), float(r.perimeter or 0),
            float(r.equivalent_diameter), float(r.eccentricity), float(r.solidity or np.nan),
            float(r.extent), float(r.major_axis_length), float(r.minor_axis_length),
            float(r.orientation), float(4*np.pi*r.area/(r.perimeter**2) if r.perimeter>0 else np.nan),
            float(gry_vals.mean()), float(np.median(gry_vals)), float(gry_vals.std(ddof=0)),
            float(h_vals.mean()), float(h_vals.std(ddof=0)),
            float(img_rgb[r.coords[:,0], r.coords[:,1], 0].mean()),
            float(img_rgb[r.coords[:,0], r.coords[:,1], 1].mean()),
            float(img_rgb[r.coords[:,0], r.coords[:,1], 2].mean())
        ))
    return rows

def process_patch(patch_rgb, slide_id, patch_name, out_dir, x0, y0, csv_path):
    if percent_tissue(patch_rgb) < TISSUE_MIN_FRACTION: return []
    labels = filter_instances(run_cellpose(patch_rgb), patch_rgb)
    if labels.max() == 0: return []
    Path(os.path.join(out_dir,"patches_w_outlines")).mkdir(parents=True, exist_ok=True)
    draw_overlay(patch_rgb, labels).save(os.path.join(out_dir,"patches_w_outlines",f"{patch_name}.jpg"))
    return extract_features(labels, patch_rgb, slide_id, x0, y0)

def append_rows_to_csv(rows, csv_path):
    if not rows: return
    pd.DataFrame(rows, columns=FEATURE_COLUMNS).to_csv(
        csv_path, mode="a" if os.path.exists(csv_path) else "w",
        header=not os.path.exists(csv_path), index=False
    )
