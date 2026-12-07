#!/usr/bin/env python3
"""Summarize results from multiple independent training seeds.

Input CSV has columns seed, model, ssim, lpips, psnr, l1, edge_mae.
Each row is the mean TEST metric for a model at a distinct independent seed.
Use matched seeds for models so between-model differences are paired by seed.
"""
import argparse
import math
import pandas as pd
import numpy as np


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True)
    ap.add_argument('--baseline',default='M1')
    ap.add_argument('--candidate',default='M3')
    args=ap.parse_args()
    df=pd.read_csv(args.csv)
    cols=['ssim','lpips','psnr','l1','edge_mae']
    ref=df[df.model==args.baseline][['seed']+cols]
    cmp=df[df.model==args.candidate][['seed']+cols]
    if ref.seed.duplicated().any() or cmp.seed.duplicated().any():
        raise ValueError('One row per model and independent training seed is required')
    z=ref.merge(cmp,on='seed',suffixes=('_a','_b'))
    if len(z)<2:
        raise ValueError('At least two paired seeds needed; preferably five or more')
    from scipy.stats import t
    n=len(z)
    critical=t.ppf(.975,n-1)
    print(f'Paired independent training seeds: {n}')
    for met in cols:
        differences=(z[f'{met}_b']-z[f'{met}_a']).to_numpy()
        mean=differences.mean()
        sd=differences.std(ddof=1)
        margin=critical*sd/math.sqrt(n)
        print(f'{met:10s} delta({args.candidate}-{args.baseline})={mean:+.5f}, '
              f'95% t CI=[{mean-margin:+.5f}, {mean+margin:+.5f}]')
    print('Small-n intervals may be highly unstable; report individual run results as well.')

if __name__=='__main__':
    main()
