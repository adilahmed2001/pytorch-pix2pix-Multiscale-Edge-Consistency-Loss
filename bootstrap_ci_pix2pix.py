#!/usr/bin/env python3
"""Pix2Pix 95% image-level bootstrap CIs for fixed trained checkpoints.

Input: evaluate_test.py's combined test_per_image_metrics.csv, columns:
model,image,ssim,lpips,psnr,l1,edge_mae

Outputs:
  model_metric_ci95.csv: percentile bootstrap CIs for each model's mean metric
  paired_model_differences_ci95.csv: paired percentile bootstrap CIs for
      each candidate minus the reference, resampling the same image IDs
  bootstrap_tables_ieee.tex: IEEEtran-friendly LaTeX tables (optional for report)

This only quantifies variability across images conditional on these already
trained models and this evaluation set. It does NOT estimate seed-to-seed
training variability or correct for test-guided hyperparameter selection.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("ssim", "lpips", "psnr", "l1", "edge_mae")
HIGHER_BETTER = {"ssim", "psnr"}


def tex_escape(text: str) -> str:
    return (text.replace('\\', r'\textbackslash{}')
                .replace('_', r'\_').replace('&', r'\&')
                .replace('%', r'\%').replace('#', r'\#'))


def build_latex(model_df: pd.DataFrame, paired_df: pd.DataFrame) -> str:
    def row_lines(df, label_field, value_field):
        out = []
        for label, group in df.groupby(label_field, sort=False):
            lookup = group.set_index("metric")
            pieces = []
            for metric in METRICS:
                v = lookup.loc[metric]
                pieces.append(
                    f"{v[value_field]:.4f} [{v['ci95_lower']:.4f}, {v['ci95_upper']:.4f}]"
                )
            out.append(tex_escape(str(label)) + " & " + " & ".join(pieces) + ' \\\\')
        return "\n".join(out)

    table_header = (r"Model & SSIM$\uparrow$ & LPIPS$\downarrow$ & "
                    r"PSNR$\uparrow$ & L1$\downarrow$ & Edge MAE$\downarrow$ \\")
    model_rows = row_lines(model_df, "model", "mean")
    paired_rows = row_lines(paired_df, "comparison", "difference_candidate_minus_reference")
    return "\n".join([
        "% Include \\usepackage{graphicx} and \\usepackage{booktabs} in your IEEEtran preamble.",
        "% 95% bootstrap percentile intervals across test images, conditional on fixed models.",
        r"\begin{table}[t]", r"\caption{Test-Image Bootstrap Confidence Intervals for Model Mean Metrics (95\% CI)}",
        r"\label{tab:bootstrap_model_ci}", r"\centering\scriptsize", r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}", r"\toprule", table_header, r"\midrule", model_rows,
        r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", "",
        r"\begin{table}[t]", r"\caption{Paired Bootstrap Differences in Test Metrics (95\% CI)}",
        r"\label{tab:bootstrap_paired_ci}", r"\centering\scriptsize", r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}", r"\toprule", table_header, r"\midrule", paired_rows,
        r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", "",
    ])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True,
                        help="Path to evaluate_test.py test_per_image_metrics.csv")
    parser.add_argument("--models", nargs="+", default=[
        "M1_baseline", "M2_single_edge", "M3_multiscale_edge"
    ], help="Models to include (exact labels in the CSV)")
    parser.add_argument("--reference", default="M1_baseline",
                        help="Reference model for paired comparisons")
    parser.add_argument("--replicates", type=int, default=10000,
                        help="Number of bootstrap resamples; default 10000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="./bootstrap_ci_results")
    return parser.parse_args()


def main():
    a = parse_args()
    if a.replicates < 100:
        raise ValueError("Use at least 100 bootstrap resamples; 10,000 recommended.")
    if not a.models or len(set(a.models)) != len(a.models):
        raise ValueError("--models must contain unique names.")
    if a.reference not in a.models:
        raise ValueError("--reference must appear in --models.")

    path = Path(a.input)
    df = pd.read_csv(path)
    needed = {"model", "image", *METRICS}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    present = set(df["model"].astype(str))
    absent = [m for m in a.models if m not in present]
    if absent:
        raise ValueError(
            f"Requested models not in CSV: {absent}. Available: {sorted(present)}. "
            "Rerun evaluate_test.py with --names for all requested models, "
            "preferably into a separate metrics_dir."
        )

    df = df[df["model"].isin(a.models)].copy()
    if df[["model", "image"]].duplicated().any():
        duplicate_rows = df.loc[df[["model", "image"]].duplicated(), ["model", "image"]]
        raise ValueError(f"Duplicate model-image rows:\n{duplicate_rows.head()}")

    # Strict same-image matching is essential for paired CIs.
    ref_set = set(df.loc[df.model == a.reference, "image"].astype(str))
    if not ref_set:
        raise ValueError("No images in the reference model.")
    for m in a.models:
        image_set = set(df.loc[df.model == m, "image"].astype(str))
        if ref_set != image_set:
            raise ValueError(
                f"Model {m} is not paired exactly with {a.reference}: "
                f"missing={len(ref_set - image_set)}, extra={len(image_set - ref_set)}."
            )

    image_order = sorted(ref_set)
    n = len(image_order)
    # Values shape: [metric][image, model]. Same order for all models.
    arrays = {}
    for metric in METRICS:
        values = df.pivot(index="image", columns="model", values=metric)
        arr = values.loc[image_order, a.models].to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite or missing values in metric {metric}")
        arrays[metric] = arr

    rng = np.random.default_rng(a.seed)
    bootstrap = {metric: np.empty((a.replicates, len(a.models)), dtype=np.float64)
                 for metric in METRICS}
    # Identical bootstrap image selections for every metric and model.
    chunk_size = 1000
    for start in range(0, a.replicates, chunk_size):
        stop = min(start + chunk_size, a.replicates)
        idx = rng.integers(0, n, size=(stop - start, n))
        for metric in METRICS:
            bootstrap[metric][start:stop] = arrays[metric][idx].mean(axis=1)

    model_rows = []
    paired_rows = []
    reference_idx = a.models.index(a.reference)
    for metric in METRICS:
        observed = arrays[metric].mean(axis=0)
        draws = bootstrap[metric]
        lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
        for j, model in enumerate(a.models):
            model_rows.append({
                "model": model, "metric": metric, "n_images": n,
                "mean": observed[j], "ci95_lower": lower[j], "ci95_upper": upper[j],
                "preferred_direction": "higher" if metric in HIGHER_BETTER else "lower"
            })
            if model == a.reference:
                continue
            paired_draws = draws[:, j] - draws[:, reference_idx]
            paired_low, paired_high = np.quantile(paired_draws, [0.025, 0.975])
            paired_rows.append({
                "comparison": f"{model} - {a.reference}",
                "reference": a.reference, "candidate": model,
                "metric": metric, "n_paired_images": n,
                "mean_reference": observed[reference_idx],
                "mean_candidate": observed[j],
                "difference_candidate_minus_reference": observed[j] - observed[reference_idx],
                "ci95_lower": paired_low, "ci95_upper": paired_high,
                "interval_excludes_zero": bool(paired_low > 0 or paired_high < 0),
                "preferred_direction": "higher" if metric in HIGHER_BETTER else "lower"
            })

    model_results = pd.DataFrame(model_rows)
    pair_results = pd.DataFrame(paired_rows)
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_results.to_csv(out_dir / "model_metric_ci95.csv", index=False)
    pair_results.to_csv(out_dir / "paired_model_differences_ci95.csv", index=False)
    (out_dir / "bootstrap_tables_ieee.tex").write_text(
        build_latex(model_results, pair_results), encoding="utf-8"
    )

    print(f"\nMatched {n} test images across {len(a.models)} models.")
    print(f"Bootstrap: {a.replicates} paired image resamples; percentile 95% intervals; seed={a.seed}.")
    print("\n=== Individual model mean CIs ===")
    print(model_results.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\n=== Paired differences (candidate - reference) ===")
    print(pair_results.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nSaved 3 files under: {out_dir.resolve()}")
    print("\nInterpretation: CIs reflect variation across sampled images for these fixed trained models.")
    print("They DO NOT estimate run-to-run training uncertainty; no additional training is performed.")
    print("Exploratory test-guided tuning and comparisons of many metrics also require caution.")


if __name__ == "__main__":
    main()
