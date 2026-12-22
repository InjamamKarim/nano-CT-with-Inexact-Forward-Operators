#!/usr/bin/env python3
"""Evaluate Module 1: Operator Posterior calibration and RESESOP downstream gain."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_metrics
from module_1_operator_posterior.operator_data import (
    MotionOperatorFamily,
    generate_operator_error_dataset,
)
from module_1_operator_posterior.operator_posterior import (
    ConditionalAffineCouplingFlow,
    evaluate_operator_posterior_calibration,
    posterior_eta_post,
    train_operator_posterior,
)
from track_b_pnp_unrolled.resesop_core import resesop_kaczmarz


def run_benchmark(
    out_csv: Path,
    size: int = 16,
    n_angles: int = 16,
    n_train: int = 48,
    n_test: int = 12,
    n_post_samples: int = 12,
    seed: int = 0,
) -> pd.DataFrame:
    family = MotionOperatorFamily(
        im_shape=(size, size), num_angles=n_angles, latent_dim=4, max_angle_err_rad=0.06
    )
    train_set = generate_operator_error_dataset(family, n_samples=n_train, noise_std=0.008, seed=seed)
    test_set = generate_operator_error_dataset(family, n_samples=n_test, noise_std=0.008, seed=seed + 100)

    y_train = torch.from_numpy(np.stack([s.y_delta for s in train_set])).float()
    z_train = torch.from_numpy(np.stack([s.z_true for s in train_set])).float()

    y_dim = int(np.prod(y_train.shape[1:]))
    flow = ConditionalAffineCouplingFlow(latent_dim=4, y_dim=y_dim, cond_dim=24, hidden_dim=48, n_layers=4)
    train_operator_posterior(flow, y_train, z_train, epochs=80, lr=3e-3, batch_size=16, seed=seed)

    # Fixed scalar eta baseline = mean training true operator-error ray proxy
    fixed_eta_ray = float(
        np.mean([s.delta_a_norm for s in train_set]) / np.sqrt(family.nominal_operator.matrix.shape[0])
    )

    true_norms, post_sample_matrix = [], []
    eta_posts, errs_fixed, errs_post = [], [], []
    psnr_fixed, ssim_fixed, rt_fixed = [], [], []
    psnr_post, ssim_post, rt_post = [], [], []
    mags = []

    for i, s in enumerate(test_set):
        inf = posterior_eta_post(
            flow, s.y_delta, family.nominal_operator, family.build_operator,
            num_samples=n_post_samples, seed=seed + i,
        )
        eta_ray = float(inf["eta_hat_post_ray"])
        eta_posts.append(float(inf["eta_hat_post"]))
        true_norms.append(s.delta_a_norm)
        post_sample_matrix.append(inf["eta_samples"])
        mags.append(s.motion_magnitude)

        t0 = time.perf_counter()
        rf = resesop_kaczmarz(family.nominal_operator, s.y_delta, eta=fixed_eta_ray, delta=0.008, n_iter=6)
        rt_fixed.append(time.perf_counter() - t0)
        mf = compute_metrics(rf, s.phantom)
        psnr_fixed.append(mf["PSNR"])
        ssim_fixed.append(mf["SSIM"])
        errs_fixed.append(float(np.linalg.norm(rf - s.phantom)))

        t0 = time.perf_counter()
        rp = resesop_kaczmarz(family.nominal_operator, s.y_delta, eta=eta_ray, delta=0.008, n_iter=6)
        rt_post.append(time.perf_counter() - t0)
        mp = compute_metrics(rp, s.phantom)
        psnr_post.append(mp["PSNR"])
        ssim_post.append(mp["SSIM"])
        errs_post.append(float(np.linalg.norm(rp - s.phantom)))

    cal = evaluate_operator_posterior_calibration(
        np.asarray(true_norms), np.asarray(post_sample_matrix)
    )
    pr, _ = pearsonr(eta_posts, errs_post) if np.std(eta_posts) > 0 else (float("nan"), 1.0)
    sr, _ = spearmanr(eta_posts, errs_post) if np.std(eta_posts) > 0 else (float("nan"), 1.0)

    n_params = sum(p.numel() for p in flow.parameters())
    rows = [
        {
            "method": "RESESOP-fixed-eta",
            "type": "Iterative (fixed eta)",
            "PSNR_mean": float(np.mean(psnr_fixed)),
            "PSNR_std": float(np.std(psnr_fixed)),
            "SSIM_mean": float(np.mean(ssim_fixed)),
            "SSIM_std": float(np.std(ssim_fixed)),
            "ks_pvalue": float("nan"),
            "eta_err_pearson": float("nan"),
            "eta_err_spearman": float("nan"),
            "runtime_mean_s": float(np.mean(rt_fixed)),
            "params": 0,
        },
        {
            "method": "Operator-posterior RESESOP",
            "type": "New, Module 1",
            "PSNR_mean": float(np.mean(psnr_post)),
            "PSNR_std": float(np.std(psnr_post)),
            "SSIM_mean": float(np.mean(ssim_post)),
            "SSIM_std": float(np.std(ssim_post)),
            "ks_pvalue": float(cal["ks_pvalue"]),
            "eta_err_pearson": float(pr),
            "eta_err_spearman": float(sr),
            "runtime_mean_s": float(np.mean(rt_post)),
            "params": int(n_params),
        },
    ]

    # Stratify gain by motion magnitude tertiles
    mags_arr = np.asarray(mags)
    edges = np.quantile(mags_arr, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    print("Module 1 Calibration:", {k: v for k, v in cal.items() if k != "quantiles"})
    for lbl, lo, hi in zip(("low", "med", "high"), edges[:-1], edges[1:]):
        sel = (mags_arr >= lo) & (mags_arr <= hi if lbl == "high" else mags_arr < hi)
        if np.any(sel):
            print(
                f"  stratum={lbl:4s} n={int(np.sum(sel)):2d} | "
                f"fixed={np.mean(np.asarray(psnr_fixed)[sel]):.2f} dB | "
                f"post={np.mean(np.asarray(psnr_post)[sel]):.2f} dB"
            )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Module 1 operator posterior benchmark.")
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "demo_module_1_results.csv",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_benchmark(args.out_csv, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
