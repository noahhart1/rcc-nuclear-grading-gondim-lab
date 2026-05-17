#!/usr/bin/env python3
"""
consolidate_csvs.py — Merge all per-slide v2 CSVs into consolidated_v2.csv
"""
import os, glob, sys
import pandas as pd

BASE = "/mnt/lab/digitalpathology/noah_kidney_nuclei/results"
OUT = os.path.join(BASE, "consolidated_v2.csv")

pattern = os.path.join(BASE, "*", "csv", "*_Nuclear_Features_v2.csv")
csv_files = sorted(glob.glob(pattern))

if not csv_files:
    print(f"No per-slide v2 CSVs found matching: {pattern}", file=sys.stderr)
    sys.exit(1)

print(f"Found {len(csv_files)} per-slide CSVs")

chunks = []
for i, f in enumerate(csv_files):
    try:
        df = pd.read_csv(f)
        chunks.append(df)
        if (i + 1) % 50 == 0:
            print(f"  read {i + 1}/{len(csv_files)}...")
    except Exception as e:
        print(f"  [WARN] skipping {f}: {e}")

if not chunks:
    print("No valid CSVs to merge.", file=sys.stderr)
    sys.exit(1)

big = pd.concat(chunks, ignore_index=True)
big.to_csv(OUT, index=False)
print(f"[DONE] Wrote {OUT} ({len(chunks)} slides, {len(big):,} nuclei, {len(big.columns)} columns)")
