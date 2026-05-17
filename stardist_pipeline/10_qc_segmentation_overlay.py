#!/usr/bin/env python3
"""
qc_patch_overlay.py — Re-segment one random patch from a random v3 slide
and save an annotated overlay to ~/qc_patch_v3.jpg for visual QC.

Usage:
    python qc_patch_overlay.py
    python qc_patch_overlay.py --slide TCGA-B0-5088-...svs  # specific slide
    python qc_patch_overlay.py --seed 7                      # reproducible pick
"""
import os, sys, glob, random, argparse, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from skimage import color, filters, morphology, exposure, measure
from skimage.color import rgb2hed, rgb2gray
import openslide

RESULTS_V3  = "/mnt/lab/digitalpathology/noah_kidney_nuclei/v3_reseg/results"
SVS_DIR     = "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only"
PATCH_SIZE  = 512
PROB_THRESH = 0.5
NMS_THRESH  = 0.3
AREA_MIN    = 100
AREA_MAX    = 2000
MAX_GRAY    = 0.85
RBC_THRESH  = 0.05
OUT_PATH    = os.path.expanduser("~/qc_patch_v3.jpg")


def normalize_for_stardist(tile_rgb):
    img = tile_rgb.astype(np.float32)
    out = np.empty_like(img)
    for c in range(3):
        lo, hi = np.percentile(img[..., c], [1, 99])
        out[..., c] = np.clip((img[..., c] - lo) / (hi - lo + 1e-8), 0, 1)
    return out


def tissue_mask(slide):
    W, H  = slide.dimensions
    scale = max(1, max(W, H) / 4096)
    thumb = np.array(slide.get_thumbnail((int(W/scale), int(H/scale))).convert("RGB"))
    eq    = exposure.equalize_adapthist(thumb)
    hsv   = color.rgb2hsv(eq)
    sat   = filters.gaussian(hsv[..., 1], sigma=1.0) > 0.15
    gray  = color.rgb2gray(eq)
    dark  = gray < filters.threshold_otsu(gray)
    mask  = morphology.remove_small_objects(sat & dark, 64)
    mask  = morphology.remove_small_holes(mask, 64)
    mask  = morphology.binary_closing(mask, morphology.disk(3))
    return mask.astype(np.uint8), scale


def pick_tissue_patch(slide, seed):
    mask, scale = tissue_mask(slide)
    W, H = slide.dimensions
    tiles = []
    for y in range(0, H - PATCH_SIZE, PATCH_SIZE):
        for x in range(0, W - PATCH_SIZE, PATCH_SIZE):
            cx, cy = x + PATCH_SIZE // 2, y + PATCH_SIZE // 2
            mx, my = int(cx / scale), int(cy / scale)
            if 0 <= my < mask.shape[0] and 0 <= mx < mask.shape[1] and mask[my, mx]:
                tiles.append((x, y))
    rng = random.Random(seed)
    rng.shuffle(tiles)
    return tiles[0] if tiles else (0, 0)


def run(slide_svs, seed):
    from stardist.models import StarDist2D

    print(f"Slide  : {Path(slide_svs).name}")
    slide = openslide.OpenSlide(slide_svs)
    x, y  = pick_tissue_patch(slide, seed)
    tile  = np.array(slide.read_region((x, y), 0, (PATCH_SIZE, PATCH_SIZE)).convert("RGB"))[..., :3]
    print(f"Patch  : x={x}, y={y}")

    print("Loading StarDist model...")
    model = StarDist2D.from_pretrained("2D_versatile_he")
    img_norm = normalize_for_stardist(tile)
    labels, details = model.predict_instances(img_norm, prob_thresh=PROB_THRESH, nms_thresh=NMS_THRESH)
    labels = labels.astype(np.int32)

    # Apply same filters as extraction
    g = rgb2gray(tile)
    hed = rgb2hed(tile)
    hed_h = hed[..., 0]
    keep = np.zeros_like(labels)
    n_raw = n_area = n_gray = n_rbc = 0
    for r in measure.regionprops(labels):
        n_raw += 1
        if r.area < AREA_MIN or r.area > AREA_MAX:
            n_area += 1; continue
        rr, cc = r.coords[:, 0], r.coords[:, 1]
        if g[rr, cc].mean() > MAX_GRAY:
            n_gray += 1; continue
        hem_od = hed_h[rr, cc].mean()
        if hem_od <= RBC_THRESH:
            n_rbc += 1; continue
        keep[rr, cc] = r.label
    labels_filtered = measure.label(keep > 0, connectivity=1)
    n_kept = labels_filtered.max()

    print(f"Nuclei : {n_raw} detected → {n_kept} kept "
          f"(area_filter={n_area}, gray_filter={n_gray}, rbc_filter={n_rbc})")

    # Build overlay: raw tile + green contours (kept) + red contours (rejected)
    vis = tile.copy()
    for r in measure.regionprops(labels):
        rr, cc = r.coords[:, 0], r.coords[:, 1]
        is_kept = keep[rr[0], cc[0]] > 0
        color_bgr = (0, 200, 80) if is_kept else (0, 60, 220)  # green / red (BGR)
        m   = (labels == r.label).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, color_bgr, 1)

    # Add text banner
    img_pil = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB) if vis.shape[2] == 3 else vis)
    draw = ImageDraw.Draw(img_pil)
    slide_name = Path(slide_svs).stem[:40]
    banner = (f"{slide_name}  |  patch ({x},{y})  |  "
              f"{n_kept} nuclei kept / {n_raw} detected  (green=kept, red=filtered)")
    draw.rectangle([0, 0, PATCH_SIZE, 18], fill=(20, 20, 20))
    draw.text((4, 2), banner, fill=(240, 240, 80))

    img_pil.save(OUT_PATH, quality=92)
    print(f"Saved  : {OUT_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", default=None, help="Specific SVS path or stem to use")
    ap.add_argument("--seed",  type=int, default=42)
    args = ap.parse_args()

    if args.slide:
        svs = args.slide if os.path.exists(args.slide) else \
              next(iter(glob.glob(os.path.join(SVS_DIR, f"*{args.slide}*"))), None)
        if svs is None:
            print(f"ERROR: slide not found: {args.slide}", file=sys.stderr); sys.exit(1)
    else:
        # Pick a random slide from those that have a v3 CSV
        csvs = sorted(glob.glob(os.path.join(RESULTS_V3, "*", "csv", "*_Nuclear_Features_v3.csv")))
        if not csvs:
            print("ERROR: no v3 CSVs found", file=sys.stderr); sys.exit(1)
        rng  = random.Random(args.seed)
        stem = Path(rng.choice(csvs)).parent.parent.name
        svs  = next(iter(glob.glob(os.path.join(SVS_DIR, f"{stem}.svs"))), None)
        if svs is None:
            print(f"ERROR: SVS not found for {stem}", file=sys.stderr); sys.exit(1)

    run(svs, args.seed)
