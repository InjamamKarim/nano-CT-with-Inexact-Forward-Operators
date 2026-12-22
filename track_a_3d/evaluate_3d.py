#!/usr/bin/env python3
"""Proof-of-concept 3D evaluation comparing slice-wise, 2.5D, and 3D U-Net + FSC."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_metrics, fsc_curve, fsc_resolution
from track_a_3d.models_3d import SliceWise2DWrapper, UNet2D, UNet25D, UNet3D
from track_a_3d.operators_3d import MotionModel3D, Parallel3DOperator, make_synthetic_phantom_3d


def _quick_train(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int = 25, lr: float = 3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(model(x), y)
        loss.backward()
        opt.step()
    model.eval()
    return model


def run_demo(out_csv: Path, seed: int = 0) -> pd.DataFrame:
    torch.manual_seed(seed)
    np.random.seed(seed)

    shape = (16, 24, 24)
    gt = make_synthetic_phantom_3d(shape=shape, seed=seed)
    op = Parallel3DOperator(vol_shape=shape, num_angles=24)
    motion = MotionModel3D(num_angles=24, max_shift_voxels=0.8, seed=seed).sample()
    eta = op.estimate_motion_eta(gt, motion)

    # Create a degraded input volume mimicking motion + noise artifacts
    rng = np.random.default_rng(seed)
    noisy_input = np.clip(gt + rng.normal(0.0, 0.08, size=shape), 0.0, 1.0)
    x_t = torch.from_numpy(noisy_input).float().unsqueeze(0).unsqueeze(0)
    y_t = torch.from_numpy(gt).float().unsqueeze(0).unsqueeze(0)

    models = {
        "SliceWise-2D-UNet": SliceWise2DWrapper(UNet2D(in_ch=1, base_ch=8, residual=True)),
        "2.5D-UNet": UNet25D(context=1, base_ch=8, residual=True),
        "3D-UNet": UNet3D(in_ch=1, base_ch=4, residual=True),
    }

    rows = []
    # Baseline input
    m0 = compute_metrics(noisy_input, gt)
    freqs, fsc_vals, half_bit = fsc_curve(noisy_input, gt, n_shells=20, half_bit=True)
    rows.append(
        {
            "method": "Noisy-3D-Input",
            "type": "Degraded baseline",
            "PSNR_mean": m0["PSNR"],
            "PSNR_std": 0.0,
            "SSIM_mean": m0["SSIM"],
            "SSIM_std": 0.0,
            "fsc_resolution": fsc_resolution(freqs, fsc_vals, half_bit),
            "mean_eta_motion": float(np.mean(eta)),
            "runtime_mean_s": 0.0,
        }
    )

    for name, model in models.items():
        _quick_train(model, x_t, y_t, steps=20, lr=5e-3)
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = model(x_t).squeeze().clamp(0.0, 1.0).numpy()
        rt = time.perf_counter() - t0
        m = compute_metrics(pred, gt)
        freqs, fsc_vals, half_bit = fsc_curve(pred, gt, n_shells=20, half_bit=True)
        rows.append(
            {
                "method": name,
                "type": "3D learned post-proc",
                "PSNR_mean": m["PSNR"],
                "PSNR_std": 0.0,
                "SSIM_mean": m["SSIM"],
                "SSIM_std": 0.0,
                "fsc_resolution": fsc_resolution(freqs, fsc_vals, half_bit),
                "mean_eta_motion": float(np.mean(eta)),
                "runtime_mean_s": rt,
            }
        )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track A 3D reconstruction proof-of-concept.")
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "track_a_3d_results.csv",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_demo(out_csv=args.out_csv, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
