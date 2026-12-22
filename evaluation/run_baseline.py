#!/usr/bin/env python3
"""Run unified baseline evaluation and write evaluation/baseline_results.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.data_loader import load_phantoms, load_recos
from evaluation.metrics import evaluate_method

DEFAULT_METHODS = [
    "FBP",
    "Dremel",
    "RESESOP",
    "UNet",
    "CiNN",
    "CiUNet",
    "CiNNRes",
    "CiUNetRes",
]


def _make_synthetic_demo_data(n_samples: int = 8, size: int = 64, seed: int = 0):
    """Create deterministic synthetic phantoms and noisy method outputs for smoke testing."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    phantoms = []
    for _ in range(n_samples):
        cx, cy = rng.uniform(0.35, 0.65, size=2) * size
        rad = rng.uniform(0.22, 0.34) * size
        img = ((xx - cx) ** 2 + (yy - cy) ** 2 <= rad ** 2).astype(np.float32) * 0.7
        fx, fy = rng.uniform(-0.1, 0.1, size=2) * size
        fr = rng.uniform(0.06, 0.11) * size
        img[(xx - (cx + fx)) ** 2 + (yy - (cy + fy)) ** 2 <= fr ** 2] = 0.95
        phantoms.append(img)
    phantoms = np.asarray(phantoms, dtype=np.float32)

    noise_levels = {
        "FBP": 0.14,
        "Dremel": 0.09,
        "RESESOP": 0.07,
        "UNet": 0.03,
        "CiNN": 0.06,
        "CiUNet": 0.055,
        "CiNNRes": 0.04,
        "CiUNetRes": 0.035,
    }
    recos_by_method: Dict[str, np.ndarray] = {}
    for name, sigma in noise_levels.items():
        noisy = np.clip(phantoms + rng.normal(0.0, sigma, size=phantoms.shape), 0.0, 1.0)
        recos_by_method[name] = noisy.astype(np.float32)
    return phantoms, recos_by_method


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate baseline nano-CT methods.")
    parser.add_argument("--data_dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--models_dir", type=Path, default=PROJECT_ROOT / "trained-models")
    parser.add_argument("--geometry", default="parallel-beam", choices=["parallel-beam", "fan-beam"])
    parser.add_argument("--perturbation", default="perturbed", choices=["perturbed", "unperturbed"])
    parser.add_argument("--input_method", default="resesop")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "baseline_results.csv",
    )
    parser.add_argument(
        "--synthetic_demo",
        action="store_true",
        help="Run smoke test on synthetic phantoms (writes demo_baseline_results.csv unless --out_csv is set).",
    )
    args = parser.parse_args()

    results: List[Dict[str, float | str]] = []
    if args.synthetic_demo:
        out_csv = (
            PROJECT_ROOT / "evaluation" / "demo_baseline_results.csv"
            if args.out_csv == PROJECT_ROOT / "evaluation" / "baseline_results.csv"
            else args.out_csv
        )
        phantoms, recos_map = _make_synthetic_demo_data()
        for method in args.methods:
            if method not in recos_map:
                continue
            results.append(evaluate_method(recos_map[method], phantoms, method))
    else:
        out_csv = args.out_csv
        try:
            phantoms = load_phantoms(data_dir=args.data_dir, split=args.split)
        except FileNotFoundError as exc:
            print(f"Cannot run real baseline evaluation: {exc}")
            print("Run scripts/convert_dataset.py after downloading the Zenodo datasets,")
            print("or pass --synthetic_demo to verify the harness on synthetic data.")
            return 1

        crop_shape = (255, 255)
        for method in args.methods:
            try:
                recos = load_recos(
                    method=method,
                    split=args.split,
                    data_dir=args.data_dir,
                    models_dir=args.models_dir,
                    perturbation=args.perturbation,
                    geometry=args.geometry,
                    input_method=args.input_method,
                )
            except FileNotFoundError as exc:
                print(f"Skipping {method}: {exc}")
                continue
            results.append(
                evaluate_method(recos, phantoms, method, crop_shape=crop_shape)
            )

    if not results:
        print("No reconstructions were found to evaluate.")
        return 1

    df = pd.DataFrame(results)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {len(df)} rows to {out_csv}")
    print(df[["method", "PSNR_mean", "PSNR_std", "SSIM_mean", "SSIM_std"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
