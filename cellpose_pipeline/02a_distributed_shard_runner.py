#!/usr/bin/env python3
import os, sys, subprocess, time

SLIDES_TXT = "/mnt/lab/digitalpathology/noah_kidney_nuclei/script/slides.txt"
PROC = "/mnt/lab/digitalpathology/noah_kidney_nuclei/script/process_slide.py"

def main():
    if len(sys.argv) != 3:
        print("usage: run_shard.py <shard_idx> <num_shards>", file=sys.stderr)
        sys.exit(2)
    s = int(sys.argv[1])
    k = int(sys.argv[2])
    with open(SLIDES_TXT) as f:
        slides = [l.strip() for l in f if l.strip()]
    todo = [p for i,p in enumerate(slides) if (i % k) == s]
    print(f"Shard {s}/{k}: {len(todo)} slides")
    for svs in todo:
        cmd = ["python", PROC, svs]
        print(">>", " ".join(cmd))
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"[WARN] slide failed: {svs} (rc={rc})")
        # tiny breather to be nice to IO
        time.sleep(0.1)

if __name__ == "__main__":
    main()
