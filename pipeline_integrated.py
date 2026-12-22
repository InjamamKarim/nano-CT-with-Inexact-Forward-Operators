#!/usr/bin/env python3
"""Integrated end-to-end statistical inference pipeline combining Modules 1–4.

Data flow:
    y^delta
      ├──> Module 1: operator posterior q_psi(z_A | y^delta) -> eta_hat_post, A(z_A^(k))
      ├──> Module 2: weight-shared Looped Transformer -> adaptive-depth x_hat
      ├──> Module 3: conditional flow-matching posterior (conditioned on x_hat, A^* y^delta, eta_hat_post)
      │                -> posterior samples {x^(m)}, mean, sigma_hat
      └──> Module 4: Mondrian conformal prediction (stratified by eta_hat_post)
                       -> coverage-guaranteed set C_alpha(y^delta)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (
    compute_metrics,
    gaussian_nll,
    uncertainty_calibration,
)
from module_1_operator_posterior.operator_data import (
    MotionOperatorFamily,
    generate_operator_error_dataset,
)
from module_1_operator_posterior.operator_posterior import (
    ConditionalAffineCouplingFlow,
    posterior_eta_post,
    train_operator_posterior,
)
from module_2_looped_transformer.looped_transformer import (
    LoopedTransformerReconstructor,
    train_looped_transformer,
)
from module_3_posterior_sampling.flow_matching import (
    ConditionalVelocityNet,
    sample_flow_posterior,
    train_flow_matching,
)
from module_4_conformal.conformal import MondrianConformalCalibrator


def run_integrated_pipeline(
    out_csv: Path,
    size: int = 16,
    n_angles: int = 16,
    n_train: int = 24,
    n_cal: int = 18,
    n_test: int = 12,
    alpha: float = 0.1,
    seed: int = 0,
) -> Dict[str, object]:
    family = MotionOperatorFamily(
        im_shape=(size, size), num_angles=n_angles, latent_dim=4, max_angle_err_rad=0.05
    )
    train_set = generate_operator_error_dataset(
        family, n_samples=n_train, noise_std=0.008, motion_scales=(0.15, 0.7), seed=seed
    )
    cal_set = generate_operator_error_dataset(
        family, n_samples=n_cal, noise_std=0.008, motion_scales=(0.15, 0.8), seed=seed + 100
    )
    test_set = generate_operator_error_dataset(
        family, n_samples=n_test, noise_std=0.008, motion_scales=(0.15, 0.9), seed=seed + 200
    )

    # ---- Module 1: Train conditional operator posterior q_psi(z_A | y^delta) ----
    y_tr = torch.from_numpy(np.stack([s.y_delta for s in train_set])).float()
    z_tr = torch.from_numpy(np.stack([s.z_true for s in train_set])).float()
    gt_tr = torch.from_numpy(np.stack([s.phantom for s in train_set])).float().unsqueeze(1)
    y_dim = int(np.prod(y_tr.shape[1:]))
    op_post = ConditionalAffineCouplingFlow(latent_dim=4, y_dim=y_dim, cond_dim=16, hidden_dim=32, n_layers=4)
    train_operator_posterior(op_post, y_tr, z_tr, epochs=60, lr=3e-3, batch_size=12, seed=seed)

    def _infer_eta(sample, s_seed: int) -> float:
        res = posterior_eta_post(
            op_post, sample.y_delta, family.nominal_operator, family.build_operator,
            num_samples=8, seed=s_seed,
        )
        return float(res["eta_hat_post"])

    eta_tr = torch.tensor([_infer_eta(s, seed + i) for i, s in enumerate(train_set)], dtype=torch.float32)

    # ---- Module 2: Train weight-shared Looped Transformer ----
    looped = LoopedTransformerReconstructor(
        family.nominal_operator, dim=16, patch_size=4, num_heads=4, num_blocks=1
    )
    train_looped_transformer(looped, y_tr, gt_tr, t_train=4, epochs=25, lr=8e-3, seed=seed)

    with torch.no_grad():
        x_reco_tr = looped(y_tr, n_iter=6, stop_tol=0.03)
    y_bp_tr = torch.from_numpy(
        np.stack([family.nominal_operator.adjoint(s.y_delta) for s in train_set])
    ).float().unsqueeze(1)

    # ---- Module 3: Train conditional residual endpoint flow matching ----
    fm_net = ConditionalVelocityNet(base_ch=8, time_dim=16)
    train_flow_matching(
        fm_net, x_reco_tr.detach(), gt_tr, y_cond_train=y_bp_tr, eta_post_train=eta_tr,
        src_noise_std=0.04, epochs=45, lr=4e-3, seed=seed,
    )

    def _predict_split(samples, seed_offset: int):
        means, stds, gts, etas, runtimes = [], [], [], [], []
        for i, s in enumerate(samples):
            t0 = time.perf_counter()
            eta_p = _infer_eta(s, seed_offset + i)
            y_t = torch.from_numpy(s.y_delta).float().unsqueeze(0)
            with torch.no_grad():
                x_hat = looped(y_t, n_iter=6, stop_tol=0.03)
            y_bp = torch.from_numpy(family.nominal_operator.adjoint(s.y_delta)).float()
            mean_r, std_r, _ = sample_flow_posterior(
                fm_net, x_hat, y_cond=y_bp, eta_post=eta_p,
                num_steps=6, num_samples=12, src_noise_std=0.04, seed=seed_offset + i,
            )
            runtimes.append(time.perf_counter() - t0)
            means.append(mean_r)
            stds.append(std_r)
            gts.append(s.phantom)
            etas.append(eta_p)
        return (
            np.asarray(means),
            np.asarray(stds),
            np.asarray(gts),
            np.asarray(etas),
            np.asarray(runtimes),
        )

    # ---- Module 4: Mondrian conformal calibration stratified by eta_hat_post ----
    m_c, s_c, g_c, e_c, _ = _predict_split(cal_set, seed + 1000)
    m_t, s_t, g_t, e_t, rt_t = _predict_split(test_set, seed + 2000)

    mondrian = MondrianConformalCalibrator(alpha=alpha, n_strata=3, mode="pixelwise_marginal")
    mondrian.fit(m_c, s_c, g_c, e_c)
    mon_eval = mondrian.evaluate(m_t, s_t, g_t, e_t)

    psnrs, ssims, nlls, c1s, c2s = [], [], [], [], []
    for mt, st, gt in zip(m_t, s_t, g_t):
        cm = compute_metrics(mt, gt)
        cal_i = uncertainty_calibration(mt, st, gt, eps=1e-3)
        psnrs.append(cm["PSNR"])
        ssims.append(cm["SSIM"])
        nlls.append(gaussian_nll(mt, st, gt, eps=1e-3))
        c1s.append(cal_i["within_1sigma"])
        c2s.append(cal_i["within_2sigma"])

    total_params = sum(
        p.numel()
        for mod in (op_post, looped, fm_net)
        for p in mod.parameters()
    )
    row = {
        "method": "Total UQ + conformal",
        "type": "New, Modules 1–4",
        "PSNR_mean": float(np.mean(psnrs)),
        "PSNR_std": float(np.std(psnrs)),
        "SSIM_mean": float(np.mean(ssims)),
        "SSIM_std": float(np.std(ssims)),
        "nll": float(np.mean(nlls)),
        "cov_1sigma": float(np.mean(c1s)),
        "cov_2sigma": float(np.mean(c2s)),
        "conformal_target": 1.0 - alpha,
        "conformal_coverage": float(mon_eval["overall_coverage"]),
        "interval_width": float(mon_eval["mean_interval_width"]),
        "runtime_mean_s": float(np.mean(rt_t)),
        "params": int(total_params),
    }

    df = pd.DataFrame([row])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print("Mondrian per-stratum:", mon_eval["per_stratum"])
    return {"summary": row, "mondrian": mon_eval}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run integrated Modules 1–4 pipeline.")
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "demo_integrated_results.csv",
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_integrated_pipeline(args.out_csv, alpha=args.alpha, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
