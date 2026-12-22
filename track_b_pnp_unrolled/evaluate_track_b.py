#!/usr/bin/env python3
"""Evaluate sequential RESESOP, PnP-RESESOP, and Unrolled RESESOP (Track B)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.operators_2d import build_parallel_2d_operator, make_synthetic_phantom_2d
from evaluation.metrics import compute_metrics
from track_b_pnp_unrolled.pnp_resesop import pnp_resesop
from track_b_pnp_unrolled.resesop_core import resesop_kaczmarz
from track_b_pnp_unrolled.unrolled_resesop import UnrolledRESESOPBlock, train_unrolled_resesop


def run_benchmark(out_csv: Path, size: int = 32, n_angles: int = 32, n_iter: int = 10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    op = build_parallel_2d_operator(im_shape=(size, size), num_angles=n_angles)
    gt = make_synthetic_phantom_2d(size=size, seed=seed)

    # Simulate forward data with small motion-like operator perturbation + Gaussian noise
    y_clean = op.forward(gt)
    eta = 0.015
    delta = 0.005
    y = y_clean + rng.normal(0.0, eta + delta, size=y_clean.shape)

    denoiser = lambda img: np.clip(gaussian_filter(img, sigma=0.6), 0.0, 1.0)

    rows = []

    # 1. Plain RESESOP-Kaczmarz
    t0 = time.perf_counter()
    x_res, hist_res = resesop_kaczmarz(
        op, y, eta=eta, delta=delta, rho=1.0, n_iter=n_iter,
        return_history=True, history_fn=lambda arr, it: compute_metrics(arr, gt),
    )
    rt_res = time.perf_counter() - t0
    m_res = compute_metrics(x_res, gt)
    rows.append({
        "method": "RESESOP",
        "type": "Iterative + regularization",
        "n_iter": len(hist_res),
        "PSNR_mean": m_res["PSNR"],
        "PSNR_std": 0.0,
        "SSIM_mean": m_res["SSIM"],
        "SSIM_std": 0.0,
        "runtime_mean_s": rt_res,
    })

    # 2. Sequential: RESESOP -> denoiser
    t0 = time.perf_counter()
    x_seq = denoiser(x_res)
    rt_seq = rt_res + (time.perf_counter() - t0)
    m_seq = compute_metrics(x_seq, gt)
    rows.append({
        "method": "Sequential-RESESOP+Denoiser",
        "type": "Sequential learned",
        "n_iter": len(hist_res),
        "PSNR_mean": m_seq["PSNR"],
        "PSNR_std": 0.0,
        "SSIM_mean": m_seq["SSIM"],
        "SSIM_std": 0.0,
        "runtime_mean_s": rt_seq,
    })

    # 3. PnP-RESESOP
    t0 = time.perf_counter()
    x_pnp, hist_pnp = pnp_resesop(
        op, y, eta=eta, delta=delta, rho=1.0, denoiser=denoiser,
        n_iter=n_iter, relaxation=0.5, track_history=True, gt=gt,
    )
    rt_pnp = time.perf_counter() - t0
    m_pnp = compute_metrics(x_pnp, gt)
    rows.append({
        "method": "PnP-RESESOP",
        "type": "Integrated",
        "n_iter": len(hist_pnp),
        "PSNR_mean": m_pnp["PSNR"],
        "PSNR_std": 0.0,
        "SSIM_mean": m_pnp["SSIM"],
        "SSIM_std": 0.0,
        "runtime_mean_s": rt_pnp,
    })

    # 4. Unrolled RESESOP (trained on a tiny synthetic batch for demonstration)
    torch.manual_seed(seed)
    train_gts = np.stack([make_synthetic_phantom_2d(size=size, seed=seed + i + 1) for i in range(4)])
    train_ys = np.stack([op.forward(g) + rng.normal(0.0, eta + delta, size=y_clean.shape) for g in train_gts])
    gt_t = torch.from_numpy(train_gts).float().unsqueeze(1)
    y_t = torch.from_numpy(train_ys).float()
    unrolled = UnrolledRESESOPBlock(op, n_iter=6, use_learned_prior=True, prior_channels=8)
    train_unrolled_resesop(unrolled, y_t, gt_t, epochs=15, lr=1e-2, seed=seed)

    y_test_t = torch.from_numpy(y).float().unsqueeze(0)
    x0_t = torch.zeros((1, 1, size, size), dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        x_unr = unrolled(x0_t, y_test_t).squeeze().clamp(0.0, 1.0).numpy()
    rt_unr = time.perf_counter() - t0
    m_unr = compute_metrics(x_unr, gt)
    rows.append({
        "method": "Unrolled-RESESOP",
        "type": "End-to-end learned",
        "n_iter": 6,
        "PSNR_mean": m_unr["PSNR"],
        "PSNR_std": 0.0,
        "SSIM_mean": m_unr["SSIM"],
        "SSIM_std": 0.0,
        "runtime_mean_s": rt_unr,
    })

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track B PnP & Unrolled RESESOP benchmark.")
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "track_b_results.csv",
    )
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--n_angles", type=int, default=32)
    parser.add_argument("--n_iter", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_benchmark(args.out_csv, size=args.size, n_angles=args.n_angles, n_iter=args.n_iter, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
