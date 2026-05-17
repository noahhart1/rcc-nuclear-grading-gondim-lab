#!/usr/bin/env python3
"""
consolidate_v3.py — Merge all per-slide v3 CSVs into consolidated_v3.csv

Applies post-hoc RBC filter: drops nuclei with mean_hematoxylin_OD <= 0.05
(RBCs have near-zero hematoxylin OD; real nuclei are strongly hematoxylin-positive)
"""
import os, glob, sys
import pandas as pd

BASE = "/mnt/lab/digitalpathology/noah_kidney_nuclei/v3_reseg/results"
OUT  = os.path.join(BASE, "consolidated_v3.csv")

RBC_HEM_OD_THRESH = 0.05  # nuclei at or below this are likely RBCs

pattern   = os.path.join(BASE, "*", "csv", "*_Nuclear_Features_v3.csv")
csv_files = sorted(glob.glob(pattern))

if not csv_files:
    print(f"No per-slide v3 CSVs found matching: {pattern}", file=sys.stderr)
    sys.exit(1)

print(f"Found {len(csv_files)} per-slide CSVs")

chunks = []
total_raw    = 0
total_kept   = 0
total_rbc    = 0

for i, f in enumerate(csv_files):
    try:
        df = pd.read_csv(f)
        n_raw = len(df)
        total_raw += n_raw

        # RBC filter
        rbc_mask  = df["mean_hematoxylin_OD"] <= RBC_HEM_OD_THRESH
        n_rbc     = rbc_mask.sum()
        df        = df[~rbc_mask].reset_index(drop=True)
        total_rbc += n_rbc
        total_kept += len(df)

        chunks.append(df)
        if (i + 1) % 50 == 0:
            print(f"  read {i + 1}/{len(csv_files)} ... "
                  f"cumulative raw={total_raw:,}  rbc_removed={total_rbc:,}  kept={total_kept:,}")
    except Exception as e:
        print(f"  [WARN] skipping {f}: {e}")

if not chunks:
    print("No valid CSVs to merge.", file=sys.stderr)
    sys.exit(1)

print(f"\nMerging {len(chunks)} slides...")
big = pd.concat(chunks, ignore_index=True)
big.to_csv(OUT, index=False)

rbc_pct = 100.0 * total_rbc / total_raw if total_raw > 0 else 0.0
print(f"[DONE] Wrote {OUT}")
print(f"  Slides : {len(chunks)}")
print(f"  Raw nuclei  : {total_raw:,}")
print(f"  RBC removed : {total_rbc:,}  ({rbc_pct:.1f}%)")
print(f"  Kept        : {total_kept:,}")
print(f"  Columns     : {len(big.columns)}")
