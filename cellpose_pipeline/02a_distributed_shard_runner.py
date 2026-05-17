#!/usr/bin/env python3
import os, sys, subprocess, time
from pathlib import Path

SLIDES_TXT  = "/mnt/lab/digitalpathology/noah_kidney_nuclei/script/slides.txt"
EXTRACTOR   = str(Path(__file__).parent / "02_extract_nuclei_cellpose.py")
OUTPUT_ROOT = "/mnt/lab/digitalpathology/noah_kidney_nuclei/results"

def main():
    if len(sys.argv) != 3:
        print("usage: 02a_distributed_shard_runner.py <shard_idx> <num_shards>", file=sys.stderr)
        sys.exit(2)
    s = int(sys.argv[1])
    k = int(sys.argv[2])
    with open(SLIDES_TXT) as f:
        slides = [l.strip() for l in f if l.strip()]
    todo = [p for i, p in enumerate(slides) if (i % k) == s]
    print(f"Shard {s}/{k}: {len(todo)} slides")
    for svs in todo:
        cmd = ["python", EXTRACTOR, "--svs", svs, "--output-root", OUTPUT_ROOT]
        print(">>", " ".join(cmd))
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"[WARN] slide failed: {svs} (rc={rc})")
        time.sleep(0.1)

if __name__ == "__main__":
    main()
