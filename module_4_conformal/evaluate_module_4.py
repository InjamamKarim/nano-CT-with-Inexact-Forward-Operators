#!/usr/bin/env python3
"""Evaluate Module 4: Split and Mondrian conformal prediction vs heuristic ±1σ intervals."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.data_loader import load_phantoms, load_recos
from module_4_conformal.conformal import (
    MondrianConformalCalibrator,
    SplitConformalCalibrator,
    compare_conformal_vs_heuristic,
)


def _synthetic_cal_test(n_cal: int = 120, n_test: int = 80, size: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = n_cal + n_test
    eta = rng.uniform(0.01, 0.12, size=n)
    # Heuristic sigma under-estimates uncertainty more severely at high operator error
    true_sigma = np.broadcast_to(eta[:, None, None], (n, size, size))
    heur_sigma = 0.6 * true_sigma
    gt = np.zeros((n, size, size), dtype=np.float64)
    x_hat = gt + rng.normal(0.0, true_sigma)
    return (
        (x_hat[:n_cal], heur_sigma[:n_cal], gt[:n_cal], eta[:n_cal]),
        (x_hat[n_cal:], heur_sigma[n_cal:], gt[n_cal:], eta[n_cal:]),
    )


def run_benchmark(
    out_csv: Path,
    alpha: float = 0.1,
    real_ciunet: bool = False,
    data_dir: Path = PROJECT_ROOT / "data",
    models_dir: Path = PROJECT_ROOT / "trained-models",
    seed: int = 0,
) -> pd.DataFrame:
    if real_ciunet:
        gt_all = load_phantoms(data_dir=data_dir, split="test")[:, :255, :255]
        xh_all, sig_all = load_recos(
            "CiUNet", split="test", data_dir=data_dir, models_dir=models_dir, return_std=True
        )
        if sig_all is None:
            raise FileNotFoundError("CiUNet std.npy maps not found.")
        xh_all = xh_all[:, :255, :255]
        sig_all = sig_all[:, :255, :255]
        mid = len(gt_all) // 2
        cal = (xh_all[:mid], sig_all[:mid], gt_all[:mid], np.mean(sig_all[:mid], axis=(1, 2)))
        test = (xh_all[mid:], sig_all[mid:], gt_all[mid:], np.mean(sig_all[mid:], axis=(1, 2)))
    else:
        cal, test = _synthetic_cal_test(seed=seed)

    xh_c, sig_c, gt_c, eta_c = cal
    xh_t, sig_t, gt_t, eta_t = test

    cmp_res = compare_conformal_vs_heuristic(
        xh_c, sig_c, gt_c, xh_t, sig_t, gt_t, alpha=alpha, heuristic_k=1.0
    )
    print(cmp_res["summary"])

    # Global L2 conformal set (Step 4.1)
    l2_cal = SplitConformalCalibrator(alpha=alpha, mode="l2_global")
    l2_cal.fit(xh_c, sig_c, gt_c)
    l2_res = l2_cal.evaluate(xh_t, sig_t, gt_t)

    # Mondrian-stratified conformal prediction by eta_hat_post
    mondrian = MondrianConformalCalibrator(alpha=alpha, n_strata=3, mode="pixelwise_marginal")
    mondrian.fit(xh_c, sig_c, gt_c, eta_c)
    mon_res = mondrian.evaluate(xh_t, sig_t, gt_t, eta_t)
    print("Mondrian per-stratum coverage:")
    for k, v in mon_res["per_stratum"].items():
        print(f"  {k}: cov={v['empirical_coverage']:.4f}, width={v['mean_interval_width']:.4f}, q={v['q_hat']:.3f}")

    rows = [
        {
            "method": "Heuristic ±1σ",
            "mode": "pixelwise_marginal",
            "target_coverage": 1.0 - alpha,
            "empirical_coverage": cmp_res["heuristic_coverage"],
            "mean_interval_width": cmp_res["heuristic_mean_width"],
            "q_hat": 1.0,
        },
        {
            "method": "Split-Conformal (pixelwise)",
            "mode": "pixelwise_marginal",
            "target_coverage": 1.0 - alpha,
            "empirical_coverage": cmp_res["conformal"]["empirical_coverage"],
            "mean_interval_width": cmp_res["conformal"]["mean_interval_width"],
            "q_hat": cmp_res["conformal"]["q_hat"],
        },
        {
            "method": "Split-Conformal (L2 global)",
            "mode": "l2_global",
            "target_coverage": 1.0 - alpha,
            "empirical_coverage": l2_res["empirical_coverage"],
            "mean_interval_width": l2_res["mean_interval_width"],
            "q_hat": l2_res["q_hat"],
        },
        {
            "method": "Mondrian-Conformal (eta-stratified)",
            "mode": "pixelwise_marginal",
            "target_coverage": 1.0 - alpha,
            "empirical_coverage": mon_res["overall_coverage"],
            "mean_interval_width": mon_res["mean_interval_width"],
            "q_hat": float("nan"),
        },
    ]
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Module 4 conformal prediction benchmark.")
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "demo_module_4_results.csv",
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--real_ciunet", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_benchmark(args.out_csv, alpha=args.alpha, real_ciunet=args.real_ciunet, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
