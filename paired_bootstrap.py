#!/usr/bin/env python3
"""Paired bootstrap confidence intervals for per-image test metric differences.

Requires two CSV files with one row per SAME image and columns:
 image, ssim, lpips, psnr, l1, edge_mae
Optionally supports an 'epoch' column if --epoch_a and --epoch_b are specified.

Example:
 python paired_bootstrap.py --baseline M1_test_per_image.csv \
   --candidate M2_test_per_image.csv --candidate_name M2 \
   --output_csv bootstrap_M2_vs_M1.csv

CI captures variability from sampling paired test images CONDITIONAL ON THESE
TRAINED CHECKPOINTS. It does NOT capture training-seed uncertainty.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', required=True)
    p.add_argument('--candidate', required=True)
    p.add_argument('--candidate_name', default='candidate')
    p.add_argument('--baseline_name', default='baseline')
    p.add_argument('--epoch_a', type=int, default=None)
    p.add_argument('--epoch_b', type=int, default=None)
    p.add_argument('--replicates', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output_csv', default='paired_bootstrap_results.csv')
    args=p.parse_args()
    a=pd.read_csv(args.baseline)
    b=pd.read_csv(args.candidate)
    if 'epoch' in a and args.epoch_a is not None:
        a=a[a.epoch == args.epoch_a]
    if 'epoch' in b and args.epoch_b is not None:
        b=b[b.epoch == args.epoch_b]
    if 'image' not in a.columns or 'image' not in b.columns:
        raise ValueError('Both CSVs must have an image column to pair the same images')
    if a.image.duplicated().any() or b.image.duplicated().any():
        raise ValueError('Duplicate image IDs: filter to ONE epoch per CSV first')
    metrics=['ssim', 'lpips', 'psnr', 'l1', 'edge_mae']
    for name,frame in [(args.baseline_name,a),(args.candidate_name,b)]:
        missing=set(metrics)-set(frame.columns)
        if missing:
            raise ValueError(f'{name} missing columns: {missing}')
    merged=a[['image']+metrics].merge(b[['image']+metrics], on='image', suffixes=('_a','_b'), validate='one_to_one')
    if len(merged) != len(a) or len(merged) != len(b):
        raise ValueError(f'Images do not match exactly: baseline={len(a)}, candidate={len(b)}, matched={len(merged)}')
    n=len(merged)
    rng=np.random.default_rng(args.seed)
    # Same sampled indices used for every metric; preserves pairing.
    indices=rng.integers(0,n,size=(args.replicates,n))
    rows=[]
    for met in metrics:
        d=(merged[f'{met}_b'] - merged[f'{met}_a']).to_numpy(dtype=np.float64)
        draws=d[indices].mean(axis=1)
        low,high=np.quantile(draws,[0.025,0.975])
        rows.append({'metric':met,'test_images':n,
                     'mean_baseline':merged[f'{met}_a'].mean(),
                     'mean_candidate':merged[f'{met}_b'].mean(),
                     'difference_candidate_minus_baseline':d.mean(),
                     'ci95_lower':low,'ci95_upper':high,
                     'improvement_direction':'higher' if met in ('ssim','psnr') else 'lower'})
    result=pd.DataFrame(rows)
    path=Path(args.output_csv)
    path.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(path,index=False)
    print(result.round(5).to_string(index=False))
    print(f'\nSaved {path}')
    print('These 95% paired bootstrap intervals reflect IMAGE sampling for fixed models, not seed-to-seed training variability.')

if __name__=='__main__':
    main()
