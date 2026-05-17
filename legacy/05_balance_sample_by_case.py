#!/usr/bin/env python3
"""
Create balanced sample from merged nuclei data.
Each case contributes approximately equal number of nuclei.
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path

def balanced_sample_by_case(df, total_sample_size, random_state=42):
    """
    Sample nuclei such that each case contributes equally.
    """
    print(f"Creating balanced sample of {total_sample_size:,} nuclei...")
    
    # Remove rows with missing case_id
    df = df[df['case_id'].notna()].copy()
    
    # Count nuclei per case
    case_counts = df['case_id'].value_counts().sort_index()
    n_cases = len(case_counts)
    
    print(f"\nDataset statistics:")
    print(f"Total nuclei: {len(df):,}")
    print(f"Number of cases: {n_cases}")
    print(f"Average nuclei per case: {len(df)/n_cases:,.0f}")
    print(f"Min nuclei per case: {case_counts.min():,}")
    print(f"Max nuclei per case: {case_counts.max():,}")
    
    # Calculate target per case
    target_per_case = total_sample_size // n_cases
    print(f"\nTarget per case: {target_per_case:,}")
    
    # Sample from each case
    sampled_dfs = []
    for case_id in case_counts.index:
        case_data = df[df['case_id'] == case_id]
        n_available = len(case_data)
        
        # Sample up to target (or all if fewer available)
        n_sample = min(target_per_case, n_available)
        
        if n_sample > 0:
            case_sample = case_data.sample(n=n_sample, random_state=random_state)
            sampled_dfs.append(case_sample)
    
    # Combine all samples
    result = pd.concat(sampled_dfs, ignore_index=True)
    
    print(f"\nSampling results:")
    print(f"Total sampled: {len(result):,}")
    print(f"Actual per case: {len(result)/n_cases:,.0f}")
    
    # Show grade distribution
    if 'grade' in result.columns:
        print(f"\nGrade distribution in sample:")
        grade_dist = result['grade'].value_counts().sort_index()
        for grade, count in grade_dist.items():
            print(f"  {grade}: {count:,}")
    
    # Verify balance
    sample_case_counts = result['case_id'].value_counts()
    print(f"\nSample balance check:")
    print(f"Min per case: {sample_case_counts.min():,}")
    print(f"Max per case: {sample_case_counts.max():,}")
    print(f"Std dev: {sample_case_counts.std():.1f}")
    
    return result

def main():
    parser = argparse.ArgumentParser(description='Create balanced sample from merged nuclei data')
    parser.add_argument('--merged', required=True, help='Path to merged parquet file')
    parser.add_argument('--total', type=int, default=100000, help='Total nuclei to sample (default: 100000)')
    parser.add_argument('--out', required=True, help='Output parquet file path')
    parser.add_argument('--stratify', action='store_true', help='(Ignored - kept for compatibility)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Load merged data
    print(f"Loading merged data from: {args.merged}")
    df = pd.read_parquet(args.merged)
    
    print(f"Loaded {len(df):,} nuclei from {df['case_id'].nunique()} cases")
    
    # Create balanced sample (simple version, no stratification)
    sample = balanced_sample_by_case(df, args.total, random_state=args.seed)
    
    # Save
    print(f"\nSaving to: {args.out}")
    sample.to_parquet(args.out, index=False)
    
    file_size = Path(args.out).stat().st_size
    print(f"Done! File size: {file_size / 1e6:.2f} MB")
    
    # Memory reduction
    original_size = df.memory_usage(deep=True).sum()
    sample_size = sample.memory_usage(deep=True).sum()
    print(f"Memory reduction: {original_size/1e9:.2f} GB -> {sample_size/1e6:.2f} MB")
    print(f"Reduction factor: {original_size/sample_size:.1f}x")

if __name__ == '__main__':
    main()
