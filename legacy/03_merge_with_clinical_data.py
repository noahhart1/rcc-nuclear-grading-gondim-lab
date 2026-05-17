#!/usr/bin/env python3
import pandas as pd
import numpy as np
import argparse
import re
from pathlib import Path

def extract_tcga_case_id(slide_name):
    match = re.search(r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})', slide_name)
    if match:
        return match.group(1)
    return None

def normalize_grade(grade_str):
    if pd.isna(grade_str) or grade_str == '--' or grade_str == '':
        return 'GX'
    
    grade_str = str(grade_str).strip().upper()
    
    if grade_str in ['G1', 'G2', 'G3', 'G4', 'GX']:
        return grade_str
    
    if grade_str in ['1', '2', '3', '4']:
        return f'G{grade_str}'
    
    match = re.search(r'[1-4]', grade_str)
    if match:
        return f'G{match.group()}'
    
    return 'GX'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nuclei', required=True)
    parser.add_argument('--clinical', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--keep-gx', action='store_true')
    args = parser.parse_args()
    
    print(f"Loading clinical data from: {args.clinical}")
    clinical = pd.read_csv(args.clinical, sep='\t', low_memory=False)
    
    print(f"Clinical file shape: {clinical.shape}")
    
    # Use the correct columns
    case_id_col = 'cases.submitter_id'
    grade_col = 'diagnoses.tumor_grade'
    
    if case_id_col not in clinical.columns:
        raise ValueError(f"Column '{case_id_col}' not found")
    if grade_col not in clinical.columns:
        raise ValueError(f"Column '{grade_col}' not found")
    
    print(f"Using case ID column: {case_id_col}")
    print(f"Using grade column: {grade_col}")
    
    # No extraction needed - case IDs are already in correct format
    clinical_clean = pd.DataFrame({
        'case_id': clinical[case_id_col],
        'grade': clinical[grade_col].apply(normalize_grade)
    })
    
    # Remove rows without valid case ID
    clinical_clean = clinical_clean.dropna(subset=['case_id'])
    
    print(f"\nGrade distribution in clinical file:")
    print(clinical_clean['grade'].value_counts().sort_index())
    print(f"Total clinical cases: {len(clinical_clean)}")
    
    # Load nuclei data
    print(f"\nLoading nuclei data from: {args.nuclei}")
    nuclei = pd.read_csv(args.nuclei, low_memory=False)
    
    print(f"Nuclei data shape: {nuclei.shape}")
    
    # Extract case IDs from slide names
    slide_col = nuclei.columns[0]
    print(f"Using slide column: {slide_col}")
    
    nuclei['case_id'] = nuclei[slide_col].apply(extract_tcga_case_id)
    
    valid_cases = nuclei['case_id'].notna().sum()
    unique_cases = nuclei['case_id'].nunique()
    print(f"Extracted case IDs for {valid_cases:,} / {len(nuclei):,} nuclei")
    print(f"Unique cases in nuclei: {unique_cases}")
    
    # Check overlap before merge
    clinical_ids = set(clinical_clean['case_id'])
    nuclei_ids = set(nuclei['case_id'].dropna())
    overlap = clinical_ids & nuclei_ids
    print(f"\nCase ID overlap: {len(overlap)} cases")
    
    if len(overlap) == 0:
        print("ERROR: No overlapping case IDs found!")
        print(f"Sample clinical IDs: {list(clinical_ids)[:5]}")
        print(f"Sample nuclei IDs: {list(nuclei_ids)[:5]}")
        return
    
    # Merge
    print("\nMerging...")
    merged = nuclei.merge(clinical_clean, on='case_id', how='left')
    
    print(f"\nMerge results:")
    print(f"Total nuclei: {len(merged):,}")
    print(f"With grade: {merged['grade'].notna().sum():,}")
    print(f"Without grade: {merged['grade'].isna().sum():,}")
    
    print(f"\nGrade distribution after merge:")
    print(merged['grade'].value_counts().sort_index())
    
    # Exclude GX if requested
    if not args.keep_gx:
        print(f"\nExcluding GX cases...")
        before = len(merged)
        merged = merged[merged['grade'] != 'GX']
        print(f"Removed {before - len(merged):,} nuclei with GX grade")
        print(f"Remaining: {len(merged):,} nuclei")
        print(f"\nFinal grade distribution:")
        print(merged['grade'].value_counts().sort_index())
    
    # Save
    print(f"\nSaving to: {args.out}")
    merged.to_parquet(args.out, index=False)
    
    print(f"\nDone! Saved {len(merged):,} nuclei records")
    print(f"File size: {Path(args.out).stat().st_size / 1e9:.2f} GB")

if __name__ == '__main__':
    main()
