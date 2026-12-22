"""Preprocessing utilities for aligning real nano-CT scans with synthetic data."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def normalize_ct_intensity(
    img: np.ndarray,
    low_percentile: float = 0.0,
    high_percentile: float = 100.0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    clip: bool = True,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Normalize raw CT intensities into ``[0, 1]`` matching synthetic phantoms."""
    arr = np.asarray(img, dtype=np.float64)
    lo = float(np.percentile(arr, low_percentile)) if vmin is None else float(vmin)
    hi = float(np.percentile(arr, high_percentile)) if vmax is None else float(vmax)
    denom = max(hi - lo, eps)
    norm = (arr - lo) / denom
    if clip:
        norm = np.clip(norm, 0.0, 1.0)
    return norm.astype(np.float32), {"vmin": lo, "vmax": hi}


def estimate_motion_from_fiducials(
    measured_positions: np.ndarray,
    expected_positions: np.ndarray,
) -> Dict[str, np.ndarray | float]:
    """Estimate per-angle drift vectors and residual magnitude bound from fiducials.

    Parameters
    ----------
    measured_positions, expected_positions : np.ndarray
        Arrays of shape ``(n_angles, dim)`` or ``(n_angles, n_markers, dim)``.
    """
    meas = np.asarray(measured_positions, dtype=np.float64)
    exp = np.asarray(expected_positions, dtype=np.float64)
    if meas.shape != exp.shape:
        raise ValueError(f"Position shape mismatch: {meas.shape} vs {exp.shape}.")
    disp = meas - exp
    if disp.ndim == 3:
        mean_shift = disp.mean(axis=1)
        residuals = disp - mean_shift[:, None, :]
        residual_bound = float(np.max(np.linalg.norm(residuals, axis=-1)))
    elif disp.ndim == 2:
        mean_shift = disp
        residual_bound = 0.0
    else:
        raise ValueError(f"Expected 2D or 3D position arrays, got shape {disp.shape}.")

    shift_norms = np.linalg.norm(mean_shift, axis=-1)
    return {
        "shifts": mean_shift,
        "max_shift": float(np.max(shift_norms)),
        "mean_shift_norm": float(np.mean(shift_norms)),
        "residual_bound": residual_bound,
    }
