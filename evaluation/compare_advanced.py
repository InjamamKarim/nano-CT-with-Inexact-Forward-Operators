#!/usr/bin/env python3
"""Generate Section 6 comparison table (CSV & Markdown) across baseline and Modules 1–4."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SECTION6_TEMPLATE: List[Dict[str, str]] = [
    {"Method": "FBP", "Type": "Analytical"},
    {"Method": "Dremel", "Type": "Iterative + geometry"},
    {"Method": "RESESOP-Kaczmarz", "Type": "Iterative + regularization"},
    {"Method": "UNet post-proc", "Type": "Sequential learned"},
    {"Method": "CiNN / CiUNet", "Type": "Learned + heuristic UQ"},
    {"Method": "Operator-posterior RESESOP", "Type": "New, Module 1"},
    {"Method": "Looped Transformer", "Type": "New, Module 2"},
    {"Method": "Flow-matching posterior", "Type": "New, Module 3"},
    {"Method": "Total UQ + conformal", "Type": "New, Modules 1–4"},
]

ALIASES: Dict[str, str] = {
    "RESESOP": "RESESOP-Kaczmarz",
    "UNet": "UNet post-proc",
    "CiNN": "CiNN / CiUNet",
    "CiUNet": "CiNN / CiUNet",
}


def build_advanced_table(csv_paths: List[Path]) -> pd.DataFrame:
    rows: Dict[str, Dict[str, object]] = {
        r["Method"]: {
            "Method": r["Method"],
            "Type": r["Type"],
            "PSNR ↑": "—",
            "SSIM ↑": "—",
            "NLL ↓": "—",
            "1σ coverage": "—",
            "2σ coverage": "—",
            "Interval width ↓": "—",
            "Runtime (s)": "—",
            "Params": "—",
        }
        for r in SECTION6_TEMPLATE
    }

    for path in csv_paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            raw = str(r.get("method", r.get("Method", "unknown")))
            name = ALIASES.get(raw, raw)
            if name not in rows:
                continue
            entry = rows[name]
            if "PSNR_mean" in r and pd.notna(r["PSNR_mean"]):
                std = r.get("PSNR_std", float("nan"))
                entry["PSNR ↑"] = f"{r['PSNR_mean']:.2f} ± {std:.2f}" if pd.notna(std) else f"{r['PSNR_mean']:.2f}"
            if "SSIM_mean" in r and pd.notna(r["SSIM_mean"]):
                std = r.get("SSIM_std", float("nan"))
                entry["SSIM ↑"] = f"{r['SSIM_mean']:.4f} ± {std:.4f}" if pd.notna(std) else f"{r['SSIM_mean']:.4f}"
            if "nll" in r and pd.notna(r["nll"]):
                entry["NLL ↓"] = f"{r['nll']:.3f}"
            for col_in, col_out in (("cov_1sigma", "1σ coverage"), ("within_1sigma", "1σ coverage"),
                                    ("cov_2sigma", "2σ coverage"), ("within_2sigma", "2σ coverage")):
                if col_in in r and pd.notna(r[col_in]):
                    entry[col_out] = f"{100.0 * float(r[col_in]):.1f}%"
            if "interval_width" in r and pd.notna(r["interval_width"]):
                entry["Interval width ↓"] = f"{r['interval_width']:.4f}"
            if "runtime_mean_s" in r and pd.notna(r["runtime_mean_s"]):
                entry["Runtime (s)"] = f"{r['runtime_mean_s']:.4f}"
            if "params" in r and pd.notna(r["params"]) and int(r["params"]) > 0:
                entry["Params"] = f"{int(r['params']):,}"

    return pd.DataFrame(list(rows.values()))


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Section 6 comparison table.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=[
            PROJECT_ROOT / "evaluation" / "baseline_results.csv",
            PROJECT_ROOT / "evaluation" / "module_1_results.csv",
            PROJECT_ROOT / "evaluation" / "module_2_results.csv",
            PROJECT_ROOT / "evaluation" / "module_3_results.csv",
            PROJECT_ROOT / "evaluation" / "integrated_results.csv",
        ],
    )
    parser.add_argument("--out_csv", type=Path, default=PROJECT_ROOT / "evaluation" / "advanced_comparison_table.csv")
    parser.add_argument("--out_md", type=Path, default=PROJECT_ROOT / "evaluation" / "advanced_comparison_table.md")
    args = parser.parse_args()

    df = build_advanced_table(args.inputs)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    md = to_markdown(df)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
