#!/usr/bin/env python3
"""
Aggregate nucleus-level features to slide/case level for grade prediction.
Implements worst-area rule (≥5% high-grade nuclei → higher slide grade).
"""

import pandas as pd
import numpy as np
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve
from pathlib import Path

def compute_high_grade_score(df):
    """
    Compute high-grade (HG) score for each nucleus based on multiple features.
    Higher score = more likely to be high-grade nucleus.
    
    Features:
    - nuclear_area: larger nuclei → higher grade
    - hematoxylin_od: darker staining → higher grade  
    - circularity: less circular (more irregular) → higher grade
    - mean_gray: darker nuclei → higher grade
    """
    print("Computing high-grade scores...")
    
    # Normalize features to 0-1 scale
    features = {}
    
    # Nuclear area (larger = higher grade)
    if 'nuclear_area' in df.columns:
        area = df['nuclear_area'].values
        features['area_norm'] = (area - np.percentile(area, 5)) / (np.percentile(area, 95) - np.percentile(area, 5))
        features['area_norm'] = np.clip(features['area_norm'], 0, 1)
    
    # Hematoxylin optical density (darker = higher grade)
    if 'hematoxylin_od' in df.columns:
        hem = df['hematoxylin_od'].values
        features['hem_norm'] = (hem - np.percentile(hem, 5)) / (np.percentile(hem, 95) - np.percentile(hem, 5))
        features['hem_norm'] = np.clip(features['hem_norm'], 0, 1)
    
    # Circularity (less circular = higher grade)
    if 'circularity' in df.columns:
        circ = df['circularity'].values
        # Invert: lower circularity = higher score
        features['circ_norm'] = 1 - (circ - np.percentile(circ, 5)) / (np.percentile(circ, 95) - np.percentile(circ, 5))
        features['circ_norm'] = np.clip(features['circ_norm'], 0, 1)
    
    # Mean gray intensity (darker = higher grade)
    if 'mean_gray' in df.columns:
        gray = df['mean_gray'].values
        # Invert: darker (lower values) = higher score
        features['gray_norm'] = 1 - (gray - np.percentile(gray, 5)) / (np.percentile(gray, 95) - np.percentile(gray, 5))
        features['gray_norm'] = np.clip(features['gray_norm'], 0, 1)
    
    # Eccentricity (more elongated = higher grade)
    if 'eccentricity' in df.columns:
        ecc = df['eccentricity'].values
        features['ecc_norm'] = (ecc - np.percentile(ecc, 5)) / (np.percentile(ecc, 95) - np.percentile(ecc, 5))
        features['ecc_norm'] = np.clip(features['ecc_norm'], 0, 1)
    
    print(f"Using {len(features)} features: {list(features.keys())}")
    
    # Combine with equal weights (can be tuned)
    weights = {
        'area_norm': 0.30,
        'hem_norm': 0.25,
        'circ_norm': 0.20,
        'gray_norm': 0.15,
        'ecc_norm': 0.10
    }
    
    hg_score = np.zeros(len(df))
    total_weight = 0
    
    for feat_name, feat_values in features.items():
        weight = weights.get(feat_name, 0)
        hg_score += weight * feat_values
        total_weight += weight
    
    if total_weight > 0:
        hg_score /= total_weight
    
    print(f"HG score range: [{hg_score.min():.3f}, {hg_score.max():.3f}]")
    print(f"HG score mean: {hg_score.mean():.3f} ± {hg_score.std():.3f}")
    
    return hg_score

def aggregate_slide_features(df, slide_col='case_id', grade_col='grade'):
    """
    Aggregate nucleus-level features to slide level.
    Implements multiple aggregation strategies including worst-area rule.
    """
    print(f"\nAggregating features at slide/case level...")
    
    # Compute HG score for each nucleus
    df['hg_score'] = compute_high_grade_score(df)
    
    # Group by slide/case
    slides = df[slide_col].unique()
    n_slides = len(slides)
    print(f"Aggregating {len(df):,} nuclei from {n_slides} slides")
    
    slide_features = []
    
    for slide_id in slides:
        slide_data = df[df[slide_col] == slide_id]
        n_nuclei = len(slide_data)
        
        if n_nuclei == 0:
            continue
        
        # True grade
        true_grade = slide_data[grade_col].iloc[0] if grade_col in slide_data.columns else None
        
        # HG scores for this slide
        hg_scores = slide_data['hg_score'].values
        
        # Aggregation strategies
        features = {
            'slide_id': slide_id,
            'true_grade': true_grade,
            'n_nuclei': n_nuclei,
            
            # Summary statistics
            'hg_mean': np.mean(hg_scores),
            'hg_median': np.median(hg_scores),
            'hg_std': np.std(hg_scores),
            'hg_max': np.max(hg_scores),
            
            # Percentiles
            'hg_p75': np.percentile(hg_scores, 75),
            'hg_p90': np.percentile(hg_scores, 90),
            'hg_p95': np.percentile(hg_scores, 95),
            'hg_p99': np.percentile(hg_scores, 99),
            
            # Top-k pooling (worst-area approximation)
            'hg_top1pct': np.mean(np.sort(hg_scores)[-max(1, n_nuclei//100):]),  # Top 1%
            'hg_top2pct': np.mean(np.sort(hg_scores)[-max(1, n_nuclei//50):]),   # Top 2%
            'hg_top5pct': np.mean(np.sort(hg_scores)[-max(1, n_nuclei//20):]),   # Top 5%
            'hg_top10pct': np.mean(np.sort(hg_scores)[-max(1, n_nuclei//10):]),  # Top 10%
            
            # Fraction above thresholds
            'frac_above_p90': np.mean(hg_scores > np.percentile(hg_scores, 90)),
            'frac_above_p95': np.mean(hg_scores > np.percentile(hg_scores, 95)),
        }
        
        # Raw feature aggregations if available
        if 'nuclear_area' in slide_data.columns:
            area = slide_data['nuclear_area'].values
            features['area_mean'] = np.mean(area)
            features['area_max'] = np.max(area)
            features['area_p95'] = np.percentile(area, 95)
            features['area_top5pct'] = np.mean(np.sort(area)[-max(1, n_nuclei//20):])
        
        if 'hematoxylin_od' in slide_data.columns:
            hem = slide_data['hematoxylin_od'].values
            features['hem_mean'] = np.mean(hem)
            features['hem_max'] = np.max(hem)
            features['hem_p95'] = np.percentile(hem, 95)
        
        if 'circularity' in slide_data.columns:
            circ = slide_data['circularity'].values
            features['circ_mean'] = np.mean(circ)
            features['circ_min'] = np.min(circ)
            features['circ_p05'] = np.percentile(circ, 5)
        
        slide_features.append(features)
    
    result = pd.DataFrame(slide_features)
    
    print(f"\nCreated slide-level features: {result.shape}")
    print(f"Feature columns: {len(result.columns)}")
    
    return result

def evaluate_grade_separation(slide_df, grade_col='true_grade'):
    """
    Evaluate how well aggregated features separate low vs high grade.
    Returns AUC scores and creates visualization.
    """
    print("\nEvaluating grade separation...")
    
    # Create binary classification: G1/G2 vs G3/G4
    slide_df = slide_df.copy()
    slide_df['is_high_grade'] = slide_df[grade_col].isin(['G3', 'G4'])
    
    # Count
    n_low = (slide_df['is_high_grade'] == False).sum()
    n_high = (slide_df['is_high_grade'] == True).sum()
    print(f"Low grade (G1/G2): {n_low} slides")
    print(f"High grade (G3/G4): {n_high} slides")
    
    if n_low < 2 or n_high < 2:
        print("Warning: Not enough samples for AUC evaluation")
        return None
    
    # Evaluate multiple features
    feature_cols = [col for col in slide_df.columns if col.startswith('hg_') or 
                   col.startswith('area_') or col.startswith('hem_') or col.startswith('circ_')]
    
    aucs = {}
    for feat in feature_cols:
        try:
            auc = roc_auc_score(slide_df['is_high_grade'], slide_df[feat])
            aucs[feat] = auc
        except:
            pass
    
    # Sort by AUC
    aucs_sorted = sorted(aucs.items(), key=lambda x: x[1], reverse=True)
    
    print("\nTop 10 features by AUC:")
    for feat, auc in aucs_sorted[:10]:
        print(f"  {feat:20s}: {auc:.3f}")
    
    return aucs_sorted

def plot_grade_separation(slide_df, aucs, output_path):
    """
    Create visualization showing grade separation.
    """
    print(f"\nCreating visualization...")
    
    slide_df = slide_df.copy()
    slide_df['is_high_grade'] = slide_df['true_grade'].isin(['G3', 'G4'])
    
    # Select top features for plotting
    top_features = [feat for feat, auc in aucs[:4]]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, feat in enumerate(top_features):
        ax = axes[i]
        
        # Box plot
        low_grade_data = slide_df[~slide_df['is_high_grade']][feat]
        high_grade_data = slide_df[slide_df['is_high_grade']][feat]
        
        positions = [1, 2]
        box_data = [low_grade_data.dropna(), high_grade_data.dropna()]
        
        bp = ax.boxplot(box_data, positions=positions, widths=0.6,
                       patch_artist=True, showfliers=True)
        
        # Color boxes
        bp['boxes'][0].set_facecolor('lightblue')
        bp['boxes'][1].set_facecolor('salmon')
        
        # Add scatter points
        for j, data in enumerate(box_data):
            y = data.values
            x = np.random.normal(positions[j], 0.04, size=len(y))
            ax.scatter(x, y, alpha=0.3, s=20, c='darkblue' if j == 0 else 'darkred')
        
        # Labels
        ax.set_xticks(positions)
        ax.set_xticklabels(['Low Grade\n(G1/G2)', 'High Grade\n(G3/G4)'])
        ax.set_ylabel(feat)
        
        # AUC in title
        auc_val = [auc for f, auc in aucs if f == feat][0]
        ax.set_title(f'{feat}\nAUC = {auc_val:.3f}', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Grade Separation by Aggregated Nuclear Features', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {output_path}")
    
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='WSI-level aggregation for grade prediction')
    parser.add_argument('--merged', required=True, help='Path to merged parquet file')
    parser.add_argument('--out_csv', required=True, help='Output CSV path for slide features')
    parser.add_argument('--out_fig', required=True, help='Output figure path (PNG)')
    parser.add_argument('--slide_col', default='case_id', help='Column name for slide/case ID')
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data from: {args.merged}")
    df = pd.read_parquet(args.merged)
    print(f"Loaded {len(df):,} nuclei from {df[args.slide_col].nunique()} slides")
    
    # Aggregate to slide level
    slide_df = aggregate_slide_features(df, slide_col=args.slide_col)
    
    # Save slide-level features
    print(f"\nSaving slide features to: {args.out_csv}")
    slide_df.to_csv(args.out_csv, index=False)
    
    # Evaluate separation
    aucs = evaluate_grade_separation(slide_df)
    
    if aucs is not None:
        # Create visualization
        plot_grade_separation(slide_df, aucs, args.out_fig)
    
    print("\nDone!")
    print(f"Slide-level features saved: {args.out_csv}")
    print(f"Visualization saved: {args.out_fig}")

if __name__ == '__main__':
    main()
