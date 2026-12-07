#!/usr/bin/env python3
"""Run frozen-checkpoint M3 generator-parameter gradient diagnostics across epochs.

Place alongside diagnose_gradients.py and train.py in the repo root.
Does NOT train models or update checkpoints. Expects paired G/D numbered checkpoints.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataroot', default='./datasets/facades')
    p.add_argument('--checkpoints_dir', required=True)
    p.add_argument('--name', default='M3_multiscale_edge')
    p.add_argument('--epochs', type=int, nargs='+', default=[50, 100, 150, 200])
    p.add_argument('--max_images', type=int, default=100)
    p.add_argument('--lambda_L1', type=float, default=100.0)
    p.add_argument('--lambda_edge', type=float, default=25.0)
    p.add_argument('--edge_scale_weights', type=float, nargs=3, default=[0.5, 0.3, 0.2])
    p.add_argument('--output_dir', default='./gradient_analysis')
    p.add_argument('--skip_existing', action='store_true', help='Reuse existing epoch CSVs')
    p.add_argument('--dry_run', action='store_true', help='Print commands without executing')
    args = p.parse_args()
    if args.max_images < 1:
        p.error('--max_images must be positive')
    if len(set(args.epochs)) != len(args.epochs) or any(e < 1 for e in args.epochs):
        p.error('--epochs must be unique positive integers')
    if any(w < 0 for w in args.edge_scale_weights) or abs(sum(args.edge_scale_weights)-1) > 1e-6:
        p.error('--edge_scale_weights must be nonnegative and sum to 1')
    return args


def summarize(paths, output_dir: Path):
    metrics = ['norm_GAN','norm_L1','norm_EDGE','cos_GAN_L1','cos_GAN_EDGE',
               'cos_L1_EDGE','edge_vs_l1_norm_ratio','edge_vs_gan_norm_ratio']
    summaries = []
    for epoch, path in paths:
        df = pd.read_csv(path)
        missing = [c for c in metrics if c not in df.columns]
        if missing:
            raise ValueError(f'{path} missing columns: {missing}')
        summary = {'epoch': epoch, 'n_images': len(df)}
        for col in metrics:
            summary[f'mean_{col}'] = df[col].mean()
            summary[f'std_{col}'] = df[col].std()
        for col in ['cos_GAN_L1', 'cos_GAN_EDGE', 'cos_L1_EDGE']:
            summary[f'negative_fraction_{col}'] = (df[col] < 0).mean()
        summaries.append(summary)
    summary_df = pd.DataFrame(summaries).sort_values('epoch')
    summary_path = output_dir / 'gradient_epoch_summary.csv'
    summary_df.to_csv(summary_path, index=False)
    key_cols = [
        'epoch','n_images','mean_norm_GAN','mean_norm_L1','mean_norm_EDGE',
        'mean_edge_vs_l1_norm_ratio','mean_cos_GAN_EDGE','mean_cos_L1_EDGE',
        'negative_fraction_cos_GAN_EDGE','negative_fraction_cos_L1_EDGE'
    ]
    print('\n=== EPOCH SUMMARY ===')
    print(summary_df[key_cols].round(4).to_string(index=False))
    print(f'\nSaved: {summary_path}')
    print('These are fixed-checkpoint diagnostics, not measurements of Adam optimizer updates.')


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent
    script = root / 'diagnose_gradients.py'
    if not script.is_file():
        raise FileNotFoundError(f'Place diagnose_gradients.py next to this script: {script}')
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
    completed = []
    for epoch in args.epochs:
        outfile = output_dir / f'M3_epoch_{epoch:03d}_parameters.csv'
        ckpt_dir = Path(args.checkpoints_dir).expanduser() / args.name
        for network in ('G', 'D'):
            checkpoint = ckpt_dir / f'{epoch}_net_{network}.pth'
            if not args.dry_run and not checkpoint.is_file():
                raise FileNotFoundError(f'Required checkpoint not found: {checkpoint}')
        cmd = [sys.executable, str(script),
               '--dataroot', args.dataroot,
               '--name', args.name,
               '--checkpoints_dir', args.checkpoints_dir,
               '--model', 'pix2pix', '--direction', 'BtoA',
               '--netG', 'unet_256', '--netD', 'basic', '--gan_mode', 'vanilla',
               '--epoch', str(epoch), '--variant', 'M3',
               '--lambda_L1', str(args.lambda_L1),
               '--lambda_edge', str(args.lambda_edge),
               '--edge_scale_weights', *(str(w) for w in args.edge_scale_weights),
               '--max_images', str(args.max_images),
               '--grad_space', 'parameters', '--output_csv', str(outfile)]
        if args.dry_run:
            print(' '.join(cmd))
        elif args.skip_existing and outfile.is_file():
            print(f'Reusing {outfile}', flush=True)
        else:
            print(f'\n=== Epoch {epoch}: {args.max_images} validation images ===', flush=True)
            subprocess.run(cmd, cwd=root, check=True)
        completed.append((epoch, outfile))
    if not args.dry_run:
        summarize(completed, output_dir)


if __name__ == '__main__':
    main()
