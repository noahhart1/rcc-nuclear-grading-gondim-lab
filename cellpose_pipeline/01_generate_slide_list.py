#!/usr/bin/env python3
import os, glob
IN_DIR = "/mnt/lab/digitalpathology/tcga/wsi-kirc-dx-only"
OUT_TXT = "/mnt/lab/digitalpathology/noah_kidney_nuclei/script/slides.txt"
svs = sorted(glob.glob(os.path.join(IN_DIR, "*.svs")))
if len(svs) == 0:
    raise SystemExit(f"No SVS found in {IN_DIR}")
with open(OUT_TXT, "w") as f:
    for p in svs:
        f.write(p + "\n")
print(f"Wrote {len(svs)} slides to {OUT_TXT}")
