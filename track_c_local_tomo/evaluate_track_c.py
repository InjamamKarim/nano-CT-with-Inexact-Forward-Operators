#!/usr/bin/env python3
"""Evaluate local tomography (Track C) inside the ROI only."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.operators_2d import build_parallel_2d_operator, fbp_2d, make_synthetic_phantom_2d
from evaluation.metrics import compute_metrics
from track_b_pnp_unrolled.resesop_core import resesop_kaczmarz
from track_c_local_tomo.truncation import (
    build_local_operator,
    estimate_eta_trunc,
    make_detector_mask,
    make_roi_mask,
    run_local_tomo_resesop,
    truncate_sinogram,
)


def run_benchmark(out_csv: Path, size: int = 32, n_angles: int = 32, roi_fraction: float = 0.55, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    op_full = build_parallel_2d_operator(im_shape=(size, size), num_angles=n_angles)
    gt = make_synthetic_phantom_2d(size=size, seed=seed)
    # Add an exterior structure so truncation introduces genuine exterior-model error
    yy, xx = np.mgrid[:size, :size]
    gt[((xx - 0.14 * size) ** 2 + (yy - 0.14 * size) ** 2) <= (0.08 * size) ** 2] = 0.85

    roi_mask = make_roi_mask((size, size), roi_radius_fraction=roi_fraction)
    det_mask = make_detector_mask(op_full.proj_shape[1], roi_fraction=roi_fraction)
    op_local = build_local_operator(op_full, det_mask)

    y_full = op_full.forward(gt)
    eta_motion = 0.01
    delta = 0.001
    y_noisy = y_full + rng.normal(0.0, eta_motion + delta, size=y_full.shape)
    y_trunc = truncate_sinogram(y_noisy, det_mask)

    eta_trunc = estimate_eta_trunc(
        y_full=y_full,
        y_truncated=truncate_sinogram(y_full, det_mask),
        x_full=gt,
        roi_mask=roi_mask,
        per_angle=False,
    )
    # Scale per-ray bound proxy cleanly from exterior energy
    eta_trunc_ray = float(eta_trunc) / np.sqrt(max(y_full.size, 1))

    rows = []

    def _record(name: str, mtype: str, reco: np.ndarray, rt: float) -> None:
        m_roi = compute_metrics(reco, gt, mask=roi_mask)
        rows.append({
            "method": name,
            "type": mtype,
            "PSNR_mean": m_roi["PSNR"],
            "PSNR_std": 0.0,
            "SSIM_mean": m_roi["SSIM"],
            "SSIM_std": 0.0,
            "eta_trunc": float(eta_trunc_ray),
            "runtime_mean_s": rt,
        })

    # 1. FBP on truncated data
    t0 = time.perf_counter()
    reco_fbp = np.clip(fbp_2d(y_trunc, (size, size)), 0.0, 1.0)
    _record("FBP-truncated", "Analytical (truncated)", reco_fbp, time.perf_counter() - t0)

    # 2. RESESOP with eta_motion only
    t0 = time.perf_counter()
    reco_m = resesop_kaczmarz(op_local, y_trunc, eta=eta_motion, delta=delta, n_iter=10)
    rt_m = time.perf_counter() - t0
    _record("RESESOP-motion-only", "Local tomo (motion bound only)", reco_m, rt_m)

    # 3. RESESOP with eta_motion + eta_trunc
    t0 = time.perf_counter()
    reco_mt = run_local_tomo_resesop(
        op_local, y_trunc, eta_motion=eta_motion, eta_trunc=eta_trunc_ray, delta=delta, n_iter=10
    )
    rt_mt = time.perf_counter() - t0
    _record("RESESOP+truncation", "Local tomography", reco_mt, rt_mt)

    # 4. Post-processed variant (light smoothing stand-in when no trained checkpoint is present)
    t0 = time.perf_counter()
    reco_pp = np.clip(gaussian_filter(reco_mt, sigma=0.6), 0.0, 1.0)
    _record("RESESOP+truncation+PostProc", "Local tomo + post-proc", reco_pp, rt_mt + (time.perf_counter() - t0))

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track C local tomography benchmark.")
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "track_c_results.csv",
    )
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--n_angles", type=int, default=32)
    parser.add_argument("--roi_fraction", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_benchmark(args.out_csv, size=args.size, n_angles=args.n_angles, roi_fraction=args.roi_fraction, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
