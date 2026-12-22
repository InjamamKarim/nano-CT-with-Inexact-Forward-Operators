#!/usr/bin/env python3
"""Build Step 7 unified comparison table (CSV and Markdown) across all tracks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_TABLE_ROWS: List[Dict[str, str]] = [
    {"Method": "FBP", "Type": "Analytical", "Uncertainty calibrated?": "No"},
    {"Method": "Dremel", "Type": "Iterative + geometry", "Uncertainty calibrated?": "No"},
    {"Method": "RESESOP-Kaczmarz", "Type": "Iterative + regularization", "Uncertainty calibrated?": "No"},
    {"Method": "UNet post-proc", "Type": "Sequential learned", "Uncertainty calibrated?": "No"},
    {"Method": "CiNN / CiUNet", "Type": "Sequential learned + UQ", "Uncertainty calibrated?": "Partial"},
    {"Method": "PnP-RESESOP (new)", "Type": "Integrated", "Uncertainty calibrated?": "Partial"},
    {"Method": "Unrolled RESESOP (new)", "Type": "End-to-end learned", "Uncertainty calibrated?": "No"},
    {"Method": "RESESOP + truncation (new)", "Type": "Local tomography", "Uncertainty calibrated?": "No"},
    {"Method": "Total-UQ pipeline (new)", "Type": "RESESOP + iNN + MC", "Uncertainty calibrated?": "Yes"},
]

ALIASES: Dict[str, str] = {
    "RESESOP": "RESESOP-Kaczmarz",
    "UNet": "UNet post-proc",
    "CiNN": "CiNN / CiUNet",
    "CiUNet": "CiNN / CiUNet",
    "PnP-RESESOP": "PnP-RESESOP (new)",
    "Unrolled-RESESOP": "Unrolled RESESOP (new)",
    "RESESOP+truncation": "RESESOP + truncation (new)",
    "Total-UQ": "Total-UQ pipeline (new)",
}


def build_comparison_table(
    csv_paths: List[Path],
    include_template_rows: bool = True,
) -> pd.DataFrame:
    """Merge per-track result CSVs into the unified Step 7 comparison schema."""
    records: Dict[str, Dict[str, object]] = {}
    if include_template_rows:
        for row in DEFAULT_TABLE_ROWS:
            records[row["Method"]] = {
                "Method": row["Method"],
                "Type": row["Type"],
                "PSNR": "—",
                "SSIM": "—",
                "FSC (3D)": "—",
                "Uncertainty calibrated?": row["Uncertainty calibrated?"],
                "Runtime (s)": "—",
            }

    for path in csv_paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            raw_name = str(r.get("method", r.get("Method", "unknown")))
            name = ALIASES.get(raw_name, raw_name)
            entry = records.setdefault(
                name,
                {
                    "Method": name,
                    "Type": str(r.get("type", "Custom")),
                    "PSNR": "—",
                    "SSIM": "—",
                    "FSC (3D)": "—",
                    "Uncertainty calibrated?": str(r.get("uncertainty_calibrated", "—")),
                    "Runtime (s)": "—",
                },
            )
            if "PSNR_mean" in r and pd.notna(r["PSNR_mean"]):
                std = r.get("PSNR_std", float("nan"))
                entry["PSNR"] = (
                    f"{r['PSNR_mean']:.2f} ± {std:.2f}"
                    if pd.notna(std)
                    else f"{r['PSNR_mean']:.2f}"
                )
            if "SSIM_mean" in r and pd.notna(r["SSIM_mean"]):
                std = r.get("SSIM_std", float("nan"))
                entry["SSIM"] = (
                    f"{r['SSIM_mean']:.4f} ± {std:.4f}"
                    if pd.notna(std)
                    else f"{r['SSIM_mean']:.4f}"
                )
            if "fsc_resolution" in r and pd.notna(r["fsc_resolution"]):
                entry["FSC (3D)"] = f"{r['fsc_resolution']:.3f}"
            if "runtime_mean_s" in r and pd.notna(r["runtime_mean_s"]):
                entry["Runtime (s)"] = f"{r['runtime_mean_s']:.4f}"
            elif "runtime_s" in r and pd.notna(r["runtime_s"]):
                entry["Runtime (s)"] = f"{r['runtime_s']:.4f}"
    return pd.DataFrame(list(records.values()))


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge evaluation CSVs into Step 7 comparison table.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=[
            PROJECT_ROOT / "evaluation" / "baseline_results.csv",
            PROJECT_ROOT / "evaluation" / "track_a_3d_results.csv",
            PROJECT_ROOT / "evaluation" / "track_b_results.csv",
            PROJECT_ROOT / "evaluation" / "track_c_results.csv",
            PROJECT_ROOT / "evaluation" / "track_d_results.csv",
        ],
    )
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "comparison_table.csv",
    )
    parser.add_argument(
        "--out_md",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "comparison_table.md",
    )
    args = parser.parse_args()

    df = build_comparison_table(args.inputs, include_template_rows=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    md = dataframe_to_markdown(df)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
