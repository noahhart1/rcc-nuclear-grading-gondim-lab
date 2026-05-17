#!/usr/bin/env python3
"""
Consolidate all individual CSV files into a single consolidated.csv
Run this after all SLURM jobs complete
"""

import os
import glob
import pandas as pd
from pathlib import Path

RESULTS_DIR = "/mnt/lab/digitalpathology/noah_kidney_nuclei/results"
OUTPUT_CSV = os.path.join(RESULTS_DIR, "consolidated.csv")

def consolidate_csvs():
    print("="*50)
    print("CSV CONSOLIDATION")
    print("="*50)
    print(f"Searching in: {RESULTS_DIR}")
    print("Looking for pattern: */csv/*_Nuclear_Features.csv")
    
    csv_pattern = os.path.join(RESULTS_DIR, "*/csv/*_Nuclear_Features.csv")
    csv_files = sorted(glob.glob(csv_pattern))
    
    print(f"\nFound {len(csv_files)} CSV files")
    
    if not csv_files:
        print("ERROR: No CSV files found to consolidate!")
        return
    
    print("\nReading and concatenating CSVs...")
    dfs = []
    for i, csv_file in enumerate(csv_files, 1):
        if i % 50 == 0:
            print(f"  Processed {i}/{len(csv_files)} files...")
        try:
            df = pd.read_csv(csv_file)
            dfs.append(df)
        except Exception as e:
            print(f"  WARNING: Failed to read {csv_file}: {e}")
    
    print(f"\nSuccessfully read {len(dfs)} CSV files")
    print("Concatenating all dataframes...")
    consolidated = pd.concat(dfs, ignore_index=True)
    
    print(f"\nConsolidated statistics:")
    print(f"  Total nuclei: {len(consolidated):,}")
    print(f"  Total slides: {consolidated['slide'].nunique()}")
    print(f"  Columns: {len(consolidated.columns)}")
    print(f"  Memory usage: {consolidated.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    print(f"\nSaving to: {OUTPUT_CSV}")
    consolidated.to_csv(OUTPUT_CSV, index=False)
    
    file_size = os.path.getsize(OUTPUT_CSV) / (1024**2)
    print(f"Done! File size: {file_size:.1f} MB")
    print("="*50)

if __name__ == "__main__":
    consolidate_csvs()
