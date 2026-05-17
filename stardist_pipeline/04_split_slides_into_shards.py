#!/usr/bin/env python3
"""Split slides.txt into 10 shards for the v3 extraction array job."""
import os, math

SLIDES_TXT = "/mnt/lab/digitalpathology/noah_kidney_nuclei/slides.txt"
SHARD_DIR  = "/mnt/lab/digitalpathology/noah_kidney_nuclei/v3_reseg/script"
N_SHARDS   = 10

with open(SLIDES_TXT) as f:
    slides = [l.strip() for l in f if l.strip()]

size = math.ceil(len(slides) / N_SHARDS)
for i in range(N_SHARDS):
    chunk = slides[i*size:(i+1)*size]
    path  = os.path.join(SHARD_DIR, f"shard_v3_{i:02d}")
    with open(path, "w") as f:
        f.write("\n".join(chunk) + "\n")
    print(f"shard_v3_{i:02d}: {len(chunk)} slides")

print(f"\nTotal: {len(slides)} slides across {N_SHARDS} shards")
