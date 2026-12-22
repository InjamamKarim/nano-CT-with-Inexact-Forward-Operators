#!/usr/bin/env python3
"""Evaluate Module 3: Operator-marginalized DPS bias diagnostic and flow matching."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (
    compute_metrics,
    gaussian_nll,
    uncertainty_calibration,
    uncertainty_error_correlation,
)
from module_1_operator_posterior.operator_data import (
    MotionOperatorFamily,
    generate_operator_error_dataset,
)
from module_3_posterior_sampling.dps_marginalized import (
    TimeConditionedScoreNet,
    dps_sample,
    posterior_bias_diagnostic,
    train_diffusion_prior,
)
from module_3_posterior_sampling.flow_matching import (
    ConditionalVelocityNet,
    sample_flow_posterior,
    train_flow_matching,
)
from track_b_pnp_unrolled.resesop_core import resesop_kaczmarz


def run_benchmark(out_csv: Path, size: int = 16, n_angles: int = 16, seed: int = 0) -> pd.DataFrame:
    family = MotionOperatorFamily(
        im_shape=(size, size), num_angles=n_angles, latent_dim=4, max_angle_err_rad=0.06
    )
    dataset = generate_operator_error_dataset(family, n_samples=12, noise_std=0.008, seed=seed)
    train_data = dataset[:9]
    test_data = dataset[9:]

    x_gt_tr = torch.from_numpy(np.stack([s.phantom for s in train_data])).float().unsqueeze(1)
    # Train lightweight diffusion prior
    score_net = TimeConditionedScoreNet(in_ch=1, base_ch=8, time_dim=16)
    train_diffusion_prior(score_net, x_gt_tr, num_timesteps=25, epochs=40, lr=4e-3, seed=seed)

    # Compute classical RESESOP recos and train residual endpoint flow matching
    x_reco_tr = torch.from_numpy(
        np.stack([
            resesop_kaczmarz(family.nominal_operator, s.y_delta, eta=0.015, delta=0.008, n_iter=4)
            for s in train_data
        ])
    ).float().unsqueeze(1)
    y_bp_tr = torch.from_numpy(
        np.stack([family.nominal_operator.adjoint(s.y_delta) for s in train_data])
    ).float().unsqueeze(1)
    eta_tr = torch.tensor([s.delta_a_norm for s in train_data], dtype=torch.float32)

    fm_net = ConditionalVelocityNet(base_ch=8, time_dim=16)
    train_flow_matching(
        fm_net, x_reco_tr, x_gt_tr, y_cond_train=y_bp_tr, eta_post_train=eta_tr,
        src_noise_std=0.04, epochs=50, lr=4e-3, seed=seed,
    )

    s0 = test_data[0]
    y_t = torch.from_numpy(s0.y_delta).float()
    rng = np.random.default_rng(seed)
    # Sample K perturbed operators centered around the test sample's motion prior
    op_samples = [
        family.build_operator(s0.z_true + rng.normal(0.0, 0.25, size=family.latent_dim))
        for _ in range(4)
    ]

    t0 = time.perf_counter()
    _, _, nom_samples = dps_sample(
        score_net, y_t, [family.nominal_operator], num_samples=6, num_timesteps=20,
        likelihood_scale=0.3, noise_sigma=0.02, seed=seed,
    )
    rt_nom = time.perf_counter() - t0

    t0 = time.perf_counter()
    _, _, mar_samples = dps_sample(
        score_net, y_t, op_samples, num_samples=6, num_timesteps=20,
        likelihood_scale=0.3, noise_sigma=0.02, seed=seed,
    )
    rt_mar = time.perf_counter() - t0

    bias = posterior_bias_diagnostic(nom_samples, mar_samples, s0.phantom)
    print("DPS Posterior Bias Diagnostic:", bias)

    # Flow matching evaluation over test samples
    fm_psnr, fm_ssim, fm_nll, fm_c1, fm_c2, fm_c3, fm_rt, fm_w = [], [], [], [], [], [], [], []
    fm_corr = []
    for i, s in enumerate(test_data):
        x_r = resesop_kaczmarz(family.nominal_operator, s.y_delta, eta=0.015, delta=0.008, n_iter=4)
        y_bp = family.nominal_operator.adjoint(s.y_delta)
        t0 = time.perf_counter()
        mean_r, std_r, _ = sample_flow_posterior(
            fm_net,
            torch.from_numpy(x_r).float(),
            y_cond=torch.from_numpy(y_bp).float(),
            eta_post=s.delta_a_norm,
            num_steps=6,
            num_samples=12,
            src_noise_std=0.04,
            seed=seed + i,
        )
        fm_rt.append(time.perf_counter() - t0)
        m = compute_metrics(mean_r, s.phantom)
        cal = uncertainty_calibration(mean_r, std_r, s.phantom)
        fm_psnr.append(m["PSNR"])
        fm_ssim.append(m["SSIM"])
        fm_nll.append(gaussian_nll(mean_r, std_r, s.phantom))
        fm_c1.append(cal["within_1sigma"])
        fm_c2.append(cal["within_2sigma"])
        fm_c3.append(cal["within_3sigma"])
        fm_w.append(float(np.mean(2.0 * std_r)))
        fm_corr.append(uncertainty_error_correlation(mean_r, std_r, s.phantom)["spearman_rho"])

    rows = [
        {
            "method": "DPS-nominal",
            "type": "Biased DPS (A_nom)",
            "PSNR_mean": compute_metrics(nom_samples.mean(0), s0.phantom)["PSNR"],
            "PSNR_std": 0.0,
            "SSIM_mean": compute_metrics(nom_samples.mean(0), s0.phantom)["SSIM"],
            "SSIM_std": 0.0,
            "nll": bias["nominal_nll"],
            "cov_1sigma": bias["nominal_1sigma"],
            "cov_2sigma": bias["nominal_2sigma"],
            "interval_width": float(np.mean(2.0 * nom_samples.std(0))),
            "runtime_mean_s": rt_nom,
            "params": int(sum(p.numel() for p in score_net.parameters())),
        },
        {
            "method": "DPS-operator-marginalized",
            "type": "Marginalized DPS (Route 3A)",
            "PSNR_mean": compute_metrics(mar_samples.mean(0), s0.phantom)["PSNR"],
            "PSNR_std": 0.0,
            "SSIM_mean": compute_metrics(mar_samples.mean(0), s0.phantom)["SSIM"],
            "SSIM_std": 0.0,
            "nll": bias["marginalized_nll"],
            "cov_1sigma": bias["marginalized_1sigma"],
            "cov_2sigma": bias["marginalized_2sigma"],
            "interval_width": float(np.mean(2.0 * mar_samples.std(0))),
            "runtime_mean_s": rt_mar,
            "params": int(sum(p.numel() for p in score_net.parameters())),
        },
        {
            "method": "Flow-matching posterior",
            "type": "New, Module 3",
            "PSNR_mean": float(np.mean(fm_psnr)),
            "PSNR_std": float(np.std(fm_psnr)),
            "SSIM_mean": float(np.mean(fm_ssim)),
            "SSIM_std": float(np.std(fm_ssim)),
            "nll": float(np.mean(fm_nll)),
            "cov_1sigma": float(np.mean(fm_c1)),
            "cov_2sigma": float(np.mean(fm_c2)),
            "interval_width": float(np.mean(fm_w)),
            "runtime_mean_s": float(np.mean(fm_rt)),
            "params": int(sum(p.numel() for p in fm_net.parameters())),
        },
    ]
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Module 3 posterior sampling benchmark.")
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "demo_module_3_results.csv",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_benchmark(args.out_csv, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
