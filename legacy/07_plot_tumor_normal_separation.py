#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load full merged data
print("Loading merged data...")
df = pd.read_parquet('/mnt/lab/digitalpathology/noah_kidney_nuclei/results/merged_with_clinical_FINAL.parquet')

print(f"Total nuclei: {len(df):,}")
print(f"Available features: {df.columns.tolist()[:20]}")

# Sample cases from each grade for visualization
cases_per_grade = {}
for grade in ['G1', 'G2', 'G3', 'G4']:
    grade_cases = df[df['grade'] == grade]['case_id'].unique()
    if len(grade_cases) > 0:
        cases_per_grade[grade] = np.random.choice(grade_cases, min(3, len(grade_cases)), replace=False)

print(f"\nSelected {sum(len(v) for v in cases_per_grade.values())} cases for visualization")

# Create figure
fig, axes = plt.subplots(2, 4, figsize=(20, 10))

for i, grade in enumerate(['G1', 'G2', 'G3', 'G4']):
    if grade not in cases_per_grade:
        continue
    
    # Nuclear area plot
    ax_area = axes[0, i]
    for case in cases_per_grade[grade]:
        case_data = df[df['case_id'] == case]
        if 'nuclear_area' in df.columns:
            areas = case_data['nuclear_area'].values
            ax_area.hist(areas, bins=50, alpha=0.3, label=case[:12])
    
    ax_area.axvline(50, color='red', linestyle='--', label='Proposed threshold')
    ax_area.set_xlabel('Nuclear Area (pixels²)')
    ax_area.set_ylabel('Count')
    ax_area.set_title(f'{grade} - Nuclear Area')
    ax_area.set_xlim(0, 500)
    ax_area.legend(fontsize=8)
    
    # Eccentricity plot
    ax_ecc = axes[1, i]
    for case in cases_per_grade[grade]:
        case_data = df[df['case_id'] == case]
        if 'eccentricity' in df.columns:
            ecc = case_data['eccentricity'].values
            ax_ecc.hist(ecc, bins=50, alpha=0.3, label=case[:12])
    
    ax_ecc.axvline(0.6, color='red', linestyle='--', label='Proposed threshold')
    ax_ecc.set_xlabel('Eccentricity')
    ax_ecc.set_ylabel('Count')
    ax_ecc.set_title(f'{grade} - Eccentricity')
    ax_ecc.set_xlim(0, 1)
    ax_ecc.legend(fontsize=8)

plt.suptitle('Nuclear Features: Tumor vs Normal Separation', fontsize=16)
plt.tight_layout()
plt.savefig('/mnt/lab/digitalpathology/noah_kidney_nuclei/results/tumor_normal_separation.png', dpi=300)
print("\nSaved: tumor_normal_separation.png")

# Calculate statistics
print("\n" + "="*50)
print("FEATURE STATISTICS (ALL NUCLEI)")
print("="*50)

if 'nuclear_area' in df.columns:
    print(f"\nNuclear Area:")
    print(f"  Mean: {df['nuclear_area'].mean():.1f}")
    print(f"  Median: {df['nuclear_area'].median():.1f}")
    print(f"  5th percentile: {df['nuclear_area'].quantile(0.05):.1f}")
    print(f"  95th percentile: {df['nuclear_area'].quantile(0.95):.1f}")
    print(f"  < 50 pixels²: {(df['nuclear_area'] < 50).sum():,} ({100*(df['nuclear_area'] < 50).sum()/len(df):.1f}%)")

if 'eccentricity' in df.columns:
    print(f"\nEccentricity:")
    print(f"  Mean: {df['eccentricity'].mean():.3f}")
    print(f"  Median: {df['eccentricity'].median():.3f}")
    print(f"  < 0.6: {(df['eccentricity'] < 0.6).sum():,} ({100*(df['eccentricity'] < 0.6).sum()/len(df):.1f}%)")

if 'circularity' in df.columns:
    print(f"\nCircularity:")
    print(f"  Mean: {df['circularity'].mean():.3f}")
    print(f"  Median: {df['circularity'].median():.3f}")
    print(f"  > 0.8: {(df['circularity'] > 0.8).sum():,} ({100*(df['circularity'] > 0.8).sum()/len(df):.1f}%)")
