#!/usr/bin/env python3
import pandas as pd
import numpy as np

df = pd.read_parquet('/mnt/lab/digitalpathology/noah_kidney_nuclei/results/merged_with_clinical_FINAL.parquet')

print("Testing threshold combinations...")
print("\nNormal nuclei typically:")
print("- Small area (lymphocytes, stromal cells)")
print("- Round (high circularity)")
print("- Low eccentricity")

thresholds = {
    'area_min': [30, 40, 50, 60, 75],
    'circ_max': [0.9, 0.85, 0.8, 0.75],
    'ecc_min': [0.5, 0.55, 0.6, 0.65]
}

print("\nTesting different combinations:")
for area_min in thresholds['area_min']:
    for circ_max in thresholds['circ_max']:
        tumor_mask = (df['nuclear_area'] >= area_min) & (df['circularity'] <= circ_max)
        pct_retained = 100 * tumor_mask.sum() / len(df)
        print(f"Area >= {area_min:2d}, Circ <= {circ_max:.2f}: Retain {pct_retained:5.1f}% of nuclei ({tumor_mask.sum():,})")

print("\n" + "="*50)
print("RECOMMENDED THRESHOLDS:")
print("="*50)
print("Based on typical RCC characteristics:")
print("  nuclear_area >= 50 (filters small lymphocytes/stromal)")
print("  circularity <= 0.85 (filters round normal cells)")
print("  This typically retains 60-80% of nuclei (tumor-enriched)")
