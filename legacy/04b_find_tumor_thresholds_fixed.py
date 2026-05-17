#!/usr/bin/env python3
import pandas as pd

df = pd.read_parquet('/mnt/lab/digitalpathology/noah_kidney_nuclei/results/merged_with_clinical_FINAL.parquet')

print("Testing threshold combinations...")
print(f"Total nuclei: {len(df):,}\n")

thresholds = {
    'area_min': [30, 40, 50, 60, 75],
    'circ_max': [0.9, 0.85, 0.8, 0.75]
}

for area_min in thresholds['area_min']:
    for circ_max in thresholds['circ_max']:
        tumor_mask = (df['area_px'] >= area_min) & (df['circularity'] <= circ_max)
        pct_retained = 100 * tumor_mask.sum() / len(df)
        print(f"Area >= {area_min:2d}, Circ <= {circ_max:.2f}: {pct_retained:5.1f}% retained ({tumor_mask.sum():,} nuclei)")

print("\nRECOMMENDED: area_px >= 50, circularity <= 0.85")
