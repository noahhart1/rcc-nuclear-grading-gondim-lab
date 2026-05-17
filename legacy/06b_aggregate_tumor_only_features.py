#!/usr/bin/env python3
import pandas as pd
import numpy as np
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

def filter_tumor_nuclei(df, area_min=50, circ_max=0.85):
    print(f"\nFiltering tumor nuclei: area_px >= {area_min}, circularity <= {circ_max}")
    before = len(df)
    tumor_mask = (df['area_px'] >= area_min) & (df['circularity'] <= circ_max)
    df_tumor = df[tumor_mask].copy()
    print(f"Retained: {len(df_tumor):,} / {before:,} ({100*len(df_tumor)/before:.1f}%)")
    return df_tumor

def compute_hg_score(df):
    features = {}
    
    area = df['area_px'].values
    features['area_norm'] = (area - np.percentile(area, 5)) / (np.percentile(area, 95) - np.percentile(area, 5))
    features['area_norm'] = np.clip(features['area_norm'], 0, 1)
    
    if 'mean_hematoxylin_OD' in df.columns:
        hem = df['mean_hematoxylin_OD'].values
        features['hem_norm'] = (hem - np.percentile(hem, 5)) / (np.percentile(hem, 95) - np.percentile(hem, 5))
        features['hem_norm'] = np.clip(features['hem_norm'], 0, 1)
    
    ecc = df['eccentricity'].values
    features['ecc_norm'] = (ecc - np.percentile(ecc, 5)) / (np.percentile(ecc, 95) - np.percentile(ecc, 5))
    features['ecc_norm'] = np.clip(features['ecc_norm'], 0, 1)
    
    weights = {'area_norm': 0.4, 'hem_norm': 0.3, 'ecc_norm': 0.3}
    hg_score = np.zeros(len(df))
    total_weight = 0
    
    for feat_name, feat_values in features.items():
        weight = weights.get(feat_name, 0)
        hg_score += weight * feat_values
        total_weight += weight
    
    return hg_score / total_weight if total_weight > 0 else hg_score

def aggregate_slides(df):
    print("\nAggregating to slide level...")
    df['hg_score'] = compute_hg_score(df)
    
    slide_features = []
    for slide_id in df['case_id'].unique():
        slide_data = df[df['case_id'] == slide_id]
        n = len(slide_data)
        if n == 0:
            continue
        
        hg = slide_data['hg_score'].values
        area = slide_data['area_px'].values
        
        slide_features.append({
            'slide_id': slide_id,
            'true_grade': slide_data['grade'].iloc[0],
            'n_nuclei_tumor': n,
            'hg_mean': np.mean(hg),
            'hg_median': np.median(hg),
            'hg_p95': np.percentile(hg, 95),
            'hg_top5pct': np.mean(np.sort(hg)[-max(1, n//20):]),
            'area_mean': np.mean(area),
            'area_p95': np.percentile(area, 95),
            'area_top5pct': np.mean(np.sort(area)[-max(1, n//20):]),
        })
    
    return pd.DataFrame(slide_features)

def evaluate_and_plot(slide_df, output_path):
    slide_df['high_grade'] = slide_df['true_grade'].isin(['G3', 'G4'])
    
    n_low = (~slide_df['high_grade']).sum()
    n_high = slide_df['high_grade'].sum()
    print(f"\nLow grade: {n_low}, High grade: {n_high}")
    
    feature_cols = [c for c in slide_df.columns if c.startswith('hg_') or c.startswith('area_')]
    
    aucs = {}
    for feat in feature_cols:
        try:
            auc = roc_auc_score(slide_df['high_grade'], slide_df[feat])
            aucs[feat] = auc
        except:
            pass
    
    sorted_aucs = sorted(aucs.items(), key=lambda x: abs(x[1] - 0.5), reverse=True)
    
    print("\nTop features by AUC:")
    for feat, auc in sorted_aucs[:10]:
        print(f"  {feat:20s}: {auc:.3f}")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, (feat, auc) in enumerate(sorted_aucs[:4]):
        ax = axes[i]
        low = slide_df[~slide_df['high_grade']][feat]
        high = slide_df[slide_df['high_grade']][feat]
        
        bp = ax.boxplot([low, high], positions=[1, 2], patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        bp['boxes'][1].set_facecolor('salmon')
        
        ax.set_xticklabels(['Low (G1/G2)', 'High (G3/G4)'])
        ax.set_ylabel(feat)
        ax.set_title(f'{feat}\nAUC = {auc:.3f}', fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Grade Separation - TUMOR NUCLEI ONLY', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"\nSaved: {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--merged', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--out_fig', required=True)
    parser.add_argument('--area_min', type=float, default=50)
    parser.add_argument('--circ_max', type=float, default=0.85)
    args = parser.parse_args()
    
    print(f"Loading: {args.merged}")
    df = pd.read_parquet(args.merged)
    print(f"Loaded {len(df):,} nuclei from {df['case_id'].nunique()} cases")
    
    df_tumor = filter_tumor_nuclei(df, args.area_min, args.circ_max)
    slide_df = aggregate_slides(df_tumor)
    
    slide_df.to_csv(args.out_csv, index=False)
    print(f"\nSaved: {args.out_csv}")
    
    evaluate_and_plot(slide_df, args.out_fig)

if __name__ == '__main__':
    main()
