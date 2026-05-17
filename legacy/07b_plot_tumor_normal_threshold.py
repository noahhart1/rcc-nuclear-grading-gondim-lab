#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_parquet('/mnt/lab/digitalpathology/noah_kidney_nuclei/results/merged_with_clinical_FINAL.parquet')

print(f"Creating combined distribution plot for all {len(df):,} nuclei...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Sample for plotting (all 18M points is too much)
sample_size = 500000
df_sample = df.sample(n=min(sample_size, len(df)), random_state=42)

# 1. Area distribution
ax1 = axes[0, 0]
ax1.hist(df_sample['area_px'], bins=100, alpha=0.7, edgecolor='black')
ax1.axvline(50, color='red', linestyle='--', linewidth=2, label='Proposed threshold = 50')
ax1.set_xlabel('Nuclear Area (pixels²)', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.set_title('Nuclear Area Distribution - All Nuclei', fontsize=13, fontweight='bold')
ax1.set_xlim(0, 400)
ax1.legend(fontsize=11)
ax1.grid(alpha=0.3)

# Add percentage text
pct_below = 100 * (df['area_px'] < 50).sum() / len(df)
pct_above = 100 - pct_below
ax1.text(0.95, 0.95, f'< 50: {pct_below:.1f}%\n≥ 50: {pct_above:.1f}%', 
         transform=ax1.transAxes, ha='right', va='top', fontsize=10, 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 2. Circularity distribution
ax2 = axes[0, 1]
ax2.hist(df_sample['circularity'], bins=100, alpha=0.7, edgecolor='black', color='green')
ax2.axvline(0.85, color='red', linestyle='--', linewidth=2, label='Proposed threshold = 0.85')
ax2.set_xlabel('Circularity', fontsize=12)
ax2.set_ylabel('Count', fontsize=12)
ax2.set_title('Circularity Distribution - All Nuclei', fontsize=13, fontweight='bold')
ax2.set_xlim(0, 1)
ax2.legend(fontsize=11)
ax2.grid(alpha=0.3)

pct_above_circ = 100 * (df['circularity'] > 0.85).sum() / len(df)
pct_below_circ = 100 - pct_above_circ
ax2.text(0.05, 0.95, f'≤ 0.85: {pct_below_circ:.1f}%\n> 0.85: {pct_above_circ:.1f}%', 
         transform=ax2.transAxes, ha='left', va='top', fontsize=10, 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 3. Scatter plot: Area vs Circularity
ax3 = axes[1, 0]
scatter_sample = df.sample(n=min(100000, len(df)), random_state=42)
ax3.scatter(scatter_sample['area_px'], scatter_sample['circularity'], 
           alpha=0.05, s=1, c='blue')
ax3.axvline(50, color='red', linestyle='--', linewidth=2)
ax3.axhline(0.85, color='red', linestyle='--', linewidth=2)
ax3.set_xlabel('Nuclear Area (pixels²)', fontsize=12)
ax3.set_ylabel('Circularity', fontsize=12)
ax3.set_title('Area vs Circularity - Identifying Tumor Region', fontsize=13, fontweight='bold')
ax3.set_xlim(0, 400)
ax3.set_ylim(0, 1)
ax3.grid(alpha=0.3)

# Add region labels
ax3.text(200, 0.95, 'Normal\n(small & round)', ha='center', va='top', fontsize=10, 
        bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
ax3.text(200, 0.4, 'TUMOR\n(large & irregular)', ha='center', va='center', fontsize=11, 
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7), fontweight='bold')

# 4. By-grade comparison
ax4 = axes[1, 1]
for grade in ['G1', 'G2', 'G3', 'G4']:
    grade_data = df[df['grade'] == grade]
    if len(grade_data) > 0:
        sample_grade = grade_data.sample(n=min(50000, len(grade_data)), random_state=42)
        ax4.hist(sample_grade['area_px'], bins=50, alpha=0.5, label=grade, density=True)

ax4.axvline(50, color='red', linestyle='--', linewidth=2)
ax4.set_xlabel('Nuclear Area (pixels²)', fontsize=12)
ax4.set_ylabel('Density', fontsize=12)
ax4.set_title('Area Distribution by Grade', fontsize=13, fontweight='bold')
ax4.set_xlim(0, 400)
ax4.legend(fontsize=11)
ax4.grid(alpha=0.3)

plt.suptitle('Normal vs Tumor Separation Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('/mnt/lab/digitalpathology/noah_kidney_nuclei/results/tumor_normal_separation_combined.png', 
            dpi=300, bbox_inches='tight')
print("\nSaved: tumor_normal_separation_combined.png")

# Print summary
print("\n" + "="*60)
print("THRESHOLD SEPARATION SUMMARY")
print("="*60)
tumor_mask = (df['area_px'] >= 50) & (df['circularity'] <= 0.85)
print(f"Proposed thresholds: area_px ≥ 50, circularity ≤ 0.85")
print(f"Nuclei classified as TUMOR: {tumor_mask.sum():,} ({100*tumor_mask.sum()/len(df):.1f}%)")
print(f"Nuclei classified as NORMAL: {(~tumor_mask).sum():,} ({100*(~tumor_mask).sum()/len(df):.1f}%)")
print("\nThis threshold separates nuclei into:")
print("  TUMOR region: Large (≥50px²) AND irregular (circ ≤0.85)")
print("  NORMAL region: Small OR round")
