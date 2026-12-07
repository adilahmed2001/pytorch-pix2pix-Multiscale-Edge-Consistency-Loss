#!/usr/bin/env python3
"""Frozen-checkpoint gradient diagnostics for the user's paired Pix2Pix facade repo.

Run from the M3-model branch repository root next to train.py. This script NEVER
calls an optimizer step and NEVER modifies the checkpoint files.

EXAMPLE:
 python diagnose_gradients.py --dataroot ./datasets/facades \
   --name M3_multiscale_edge --model pix2pix --direction BtoA \
   --netG unet_256 --netD basic --gan_mode vanilla \
   --checkpoints_dir /content/drive/MyDrive/pix2pix_checkpoints \
   --epoch 150 --variant M3 --max_images 30 --grad_space image

Use --grad_space parameters for full generator-weight gradients (more expensive).
Requires the numbered <epoch>_net_G.pth AND <epoch>_net_D.pth files.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from data import create_dataset
from models import create_model
from models.edge_loss import sobel_edge_mae
from models.multiscale_edge_loss import multiscale_sobel_edge_mae
from options.train_options import TrainOptions


def parse_options():
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument('--variant', choices=['M2', 'M3'], required=True)
    cli.add_argument('--max_images', type=int, default=30)
    cli.add_argument('--grad_space', choices=['image', 'parameters'], default='image')
    cli.add_argument('--output_csv', default='gradient_diagnostics.csv')
    cli.add_argument('--edge_scale_weights', nargs=3, type=float, default=[0.5, 0.3, 0.2])
    special, remaining = cli.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    parser = TrainOptions()
    # Parsing should not overwrite the existing training options file.
    parser.print_options = lambda _opt: None
    opt = parser.parse()
    if opt.model != 'pix2pix' or opt.direction != 'BtoA':
        raise ValueError('Expected --model pix2pix --direction BtoA')
    if opt.epoch in ('latest', 'best'):
        raise ValueError('Pass a NUMBERED epoch, e.g. --epoch 150, to load both G and D.')
    if opt.lambda_L1 < 0 or opt.lambda_edge < 0:
        raise ValueError('Loss coefficients must be nonnegative.')
    if special.max_images <= 0:
        raise ValueError('--max_images must be positive')
    if any(w < 0 for w in special.edge_scale_weights) or not math.isclose(sum(special.edge_scale_weights), 1, abs_tol=1e-6):
        raise ValueError('Scale weights must be nonnegative and sum to 1')
    # Keep validation paired and deterministic, as in validate_pix2pix.py.
    opt.continue_train = True   # Load both G and D from numbered saved checkpoints.
    opt.phase = 'val'
    opt.preprocess = 'resize'
    opt.load_size = 256
    opt.crop_size = 256
    opt.no_flip = True
    opt.serial_batches = True
    opt.batch_size = 1
    opt.num_threads = 0
    opt.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return special, opt


def flat_grads(loss, targets, retain_graph):
    grads = torch.autograd.grad(loss, targets, retain_graph=retain_graph, allow_unused=True)
    # CPU storage keeps the parameter-gradient option modest in GPU memory.
    pieces = [((torch.zeros_like(t) if g is None else g).detach().flatten().cpu())
              for g, t in zip(grads, targets)]
    return torch.cat(pieces)


def cosine(a, b):
    na, nb = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if na <= 1e-15 or nb <= 1e-15:
        return float('nan')
    return float(torch.dot(a, b) / (na * nb))


def main():
    special, opt = parse_options()
    torch.manual_seed(42)
    dataset = create_dataset(opt)
    model = create_model(opt)
    model.setup(opt)             # Loads both numbered G and numbered D checkpoints.
    model.eval()                # Disable U-Net dropout and freeze BN statistics.
    model.set_requires_grad(model.netD, False)
    # Still differentiate *through* D's mathematical operations when updating G.
    weights = list(model.netG.parameters())
    rows = []
    for idx, batch in enumerate(itertools.islice(dataset, special.max_images)):
        model.set_input(batch)
        x, y = model.real_A, model.real_B
        if special.grad_space == 'image':
            with torch.no_grad():
                pred = model.netG(x)
            pred = pred.detach().requires_grad_(True)
            targets = [pred]
        else:
            pred = model.netG(x)
            targets = weights
        logits = model.netD(torch.cat((x, pred), 1))
        losses = {
            'GAN': model.criterionGAN(logits, True),
            'L1': opt.lambda_L1 * F.l1_loss(pred, y),
            'EDGE': opt.lambda_edge * (
                sobel_edge_mae(pred, y) if special.variant == 'M2'
                else multiscale_sobel_edge_mae(pred, y,
                    scales=(256, 128, 64), weights=tuple(special.edge_scale_weights))
            ),
        }
        active = [(name, loss) for name, loss in losses.items() if loss.requires_grad]
        grads = {}
        for j, (name, loss) in enumerate(active):
            grads[name] = flat_grads(loss, targets, retain_graph=(j < len(active)-1))
        norms = {name: float(torch.linalg.vector_norm(g)) for name, g in grads.items()}
        output = {'image': str(model.get_image_paths()[0]), 'grad_space': special.grad_space,
                  **{f'loss_{name}': float(losses[name].item()) for name in losses},
                  **{f'norm_{name}': value for name, value in norms.items()}}
        for a, b in [('GAN','L1'), ('GAN','EDGE'), ('L1','EDGE')]:
            output[f'cos_{a}_{b}'] = cosine(grads[a], grads[b])
        output['edge_vs_l1_norm_ratio'] = norms['EDGE'] / max(norms['L1'], 1e-12)
        output['edge_vs_gan_norm_ratio'] = norms['EDGE'] / max(norms['GAN'], 1e-12)
        rows.append(output)
        print(f"[{idx+1:02d}] cos(L1,Edge)={output['cos_L1_EDGE']:+.3f} "
              f"ratio ||gEdge||/||gL1||={output['edge_vs_l1_norm_ratio']:.3f}", flush=True)
        del grads, losses, pred, logits

    if not rows:
        raise RuntimeError('Validation dataset is empty')
    df = pd.DataFrame(rows)
    outpath = Path(special.output_csv)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outpath, index=False)
    metric_cols = [c for c in df if c.startswith(('norm_', 'cos_', 'edge_vs_'))]
    print('\nMEANS over images:')
    print(df[metric_cols].mean().round(4).to_string())
    print('\nFRACTION of examples with negative cosine:')
    for c in [k for k in metric_cols if k.startswith('cos_')]:
        print(f'  {c}: {(df[c] < 0).mean():.1%}')
    print(f'\nSaved {outpath}')
    print('Warning: these are diagnostic gradients at a fixed checkpoint, NOT proof of the cause of training results.')
    if special.grad_space == 'image':
        print('Image gradients are a lightweight proxy, not generator parameter-update gradients.')

if __name__ == '__main__':
    main()
