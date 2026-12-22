"""No-reference, task-based, and forward-consistency metrics for real nano-CT data.

Note: perceptual natural-image metrics such as BRISQUE/NIQE require optional
external libraries (e.g., ``piq`` or ``pyiqa``) and are intentionally not
re-implemented with uncalibrated constants here.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from common.operators_2d import LinearOperator2D


def gradient_sharpness(img: np.ndarray) -> float:
    """Mean gradient magnitude as a sharpness proxy (supports 2D or 3D)."""
    arr = np.asarray(img, dtype=np.float64)
    grads = np.gradient(arr)
    mag_sq = np.zeros_like(arr, dtype=np.float64)
    for g in grads:
        mag_sq += g ** 2
    return float(np.mean(np.sqrt(mag_sq)))


def artifact_power_uniform(img: np.ndarray, uniform_mask: np.ndarray) -> Dict[str, float]:
    """Variance and standard deviation inside a supposedly uniform insert/background."""
    arr = np.asarray(img, dtype=np.float64)
    m = np.asarray(uniform_mask, dtype=bool)
    if not np.any(m):
        raise ValueError("uniform_mask contains no True elements.")
    vals = arr[m]
    var = float(np.var(vals))
    return {"uniform_variance": var, "uniform_std": float(np.sqrt(var)), "uniform_mean": float(np.mean(vals))}


def contrast_to_noise_ratio(
    img: np.ndarray,
    signal_mask: np.ndarray,
    bg_mask: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Compute contrast-to-noise ratio (CNR) between signal and background masks."""
    arr = np.asarray(img, dtype=np.float64)
    sig = arr[np.asarray(signal_mask, dtype=bool)]
    bg = arr[np.asarray(bg_mask, dtype=bool)]
    if sig.size == 0 or bg.size == 0:
        raise ValueError("Signal and background masks must both be non-empty.")
    denom = np.sqrt(0.5 * (np.var(sig) + np.var(bg))) + eps
    return float(abs(np.mean(sig) - np.mean(bg)) / denom)


def forward_consistency_report(
    reco: np.ndarray,
    operator: LinearOperator2D,
    y_measured: np.ndarray,
    eta: float | np.ndarray,
    delta: float | np.ndarray = 0.001,
    rho: float = 1.0,
) -> Dict[str, float | bool]:
    """Check whether forward-projected residual ``|Ax - y|`` obeys ``delta + eta * rho``."""
    y_pred = operator.forward(reco)
    residual = np.abs(y_pred - np.asarray(y_measured, dtype=np.float64))
    bound = np.asarray(delta, dtype=np.float64) + np.asarray(eta, dtype=np.float64) * float(rho)
    within = residual <= bound
    return {
        "residual_l2": float(np.linalg.norm(residual)),
        "residual_mean": float(np.mean(residual)),
        "residual_max": float(np.max(residual)),
        "bound_mean": float(np.mean(bound)),
        "fraction_within_bound": float(np.mean(within)),
        "global_consistent": bool(np.mean(residual) <= np.mean(bound)),
    }
