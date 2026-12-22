#!/usr/bin/env python3
"""Evaluate Module 2: Looped Transformer vs fixed-depth unrolled (FLO-style) baseline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_metrics
from module_1_operator_posterior.operator_data import (
    MotionOperatorFamily,
    generate_operator_error_dataset,
)
from module_2_looped_transformer.looped_transformer import (
    LoopedTransformerReconstructor,
    train_looped_transformer,
)
from track_b_pnp_unrolled.unrolled_resesop import UnrolledRESESOPBlock, train_unrolled_resesop


def run_benchmark(out_csv: Path, size: int = 16, n_angles: int = 16, seed: int = 0) -> pd.DataFrame:
    family = MotionOperatorFamily(
        im_shape=(size, size), num_angles=n_angles, latent_dim=4, max_angle_err_rad=0.05
    )
    train_set = generate_operator_error_dataset(
        family, n_samples=10, noise_std=0.005, motion_scales=(0.1, 0.45), seed=seed
    )
    # Test set includes larger unseen motion magnitudes for extrapolation test
    test_ood = generate_operator_error_dataset(
        family, n_samples=8, noise_std=0.005, motion_scales=(0.2, 1.1), seed=seed + 50
    )

    y_tr = torch.from_numpy(np.stack([s.y_delta for s in train_set])).float()
    gt_tr = torch.from_numpy(np.stack([s.phantom for s in train_set])).float().unsqueeze(1)

    t_train = 4
    t_test = 8

    # Fixed-depth unrolled baseline (FLO-style)
    unrolled = UnrolledRESESOPBlock(
        family.nominal_operator, n_iter=t_train, use_learned_prior=True, prior_channels=14
    )
    train_unrolled_resesop(unrolled, y_tr, gt_tr, epochs=25, lr=1.5e-2, seed=seed)

    # Weight-shared Looped Transformer
    looped = LoopedTransformerReconstructor(
        family.nominal_operator, dim=16, patch_size=4, num_heads=4, num_blocks=1
    )
    train_looped_transformer(looped, y_tr, gt_tr, t_train=t_train, epochs=25, lr=8e-3, seed=seed)

    psnr_u, ssim_u, rt_u = [], [], []
    psnr_l, ssim_l, rt_l, loops_l, mags = [], [], [], [], []
    psnr_l_extrap = []

    with torch.no_grad():
        for s in test_ood:
            y_t = torch.from_numpy(s.y_delta).float().unsqueeze(0)
            x0 = torch.zeros((1, 1, size, size), dtype=torch.float32)

            t0 = time.perf_counter()
            xu = unrolled(x0, y_t).squeeze().clamp(0.0, 1.0).numpy()
            rt_u.append(time.perf_counter() - t0)
            mu = compute_metrics(xu, s.phantom)
            psnr_u.append(mu["PSNR"])
            ssim_u.append(mu["SSIM"])

            t0 = time.perf_counter()
            xl, _, _, steps = looped(y_t, n_iter=t_test, stop_tol=0.05, return_trajectory=True)
            rt_l.append(time.perf_counter() - t0)
            xl_np = xl.squeeze().clamp(0.0, 1.0).numpy()
            ml = compute_metrics(xl_np, s.phantom)
            psnr_l.append(ml["PSNR"])
            ssim_l.append(ml["SSIM"])
            loops_l.append(steps)
            mags.append(s.motion_magnitude)

            xl_full = looped(y_t, n_iter=t_test).squeeze().clamp(0.0, 1.0).numpy()
            psnr_l_extrap.append(compute_metrics(xl_full, s.phantom)["PSNR"])

    sr_depth = (
        float(spearmanr(mags, loops_l).statistic)
        if np.std(loops_l) > 0 and np.std(mags) > 0
        else float("nan")
    )
    rows = [
        {
            "method": "Fixed-Depth-Unrolled (FLO-style)",
            "type": "Fixed-depth unrolled",
            "PSNR_mean": float(np.mean(psnr_u)),
            "PSNR_std": float(np.std(psnr_u)),
            "SSIM_mean": float(np.mean(ssim_u)),
            "SSIM_std": float(np.std(ssim_u)),
            "mean_loops": float(t_train),
            "depth_motion_spearman": float("nan"),
            "extrap_T8_PSNR": float(np.mean(psnr_u)),
            "runtime_mean_s": float(np.mean(rt_u)),
            "params": int(sum(p.numel() for p in unrolled.parameters())),
        },
        {
            "method": "Looped Transformer",
            "type": "New, Module 2",
            "PSNR_mean": float(np.mean(psnr_l)),
            "PSNR_std": float(np.std(psnr_l)),
            "SSIM_mean": float(np.mean(ssim_l)),
            "SSIM_std": float(np.std(ssim_l)),
            "mean_loops": float(np.mean(loops_l)),
            "depth_motion_spearman": sr_depth,
            "extrap_T8_PSNR": float(np.mean(psnr_l_extrap)),
            "runtime_mean_s": float(np.mean(rt_l)),
            "params": int(sum(p.numel() for p in looped.parameters())),
        },
    ]

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Module 2 Looped Transformer benchmark.")
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "demo_module_2_results.csv",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_benchmark(args.out_csv, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
