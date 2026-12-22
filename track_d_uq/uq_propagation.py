"""Propagate operator-inexactness uncertainty through RESESOP and combine with iNN UQ."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from common.operators_2d import LinearOperator2D
from evaluation.metrics import (
    compute_metrics,
    gaussian_nll,
    uncertainty_calibration,
    uncertainty_error_correlation,
)
from track_b_pnp_unrolled.resesop_core import resesop_kaczmarz


def first_order_operator_variance(
    operator_inv_norm_sq: float,
    eta: float,
    x_norm: float,
    delta: float,
) -> float:
    """First-order variance bound: sigma_op^2 ~= ||T||^2 * (eta * ||x|| + delta)^2."""
    return float(operator_inv_norm_sq) * (float(eta) * float(x_norm) + float(delta)) ** 2


def mc_operator_uncertainty(
    operator_builder: Callable[[float], LinearOperator2D],
    y: np.ndarray,
    eta: float,
    n_samples: int = 20,
    delta: float = 0.001,
    rho: float = 1.0,
    tau: float = 1.00001,
    n_iter: int = 20,
    seed: int = 123,
    return_samples: bool = False,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monte Carlo propagation of operator perturbation bounds through RESESOP."""
    rng = np.random.default_rng(seed)
    recos = []
    for _ in range(n_samples):
        eta_i = float(rng.uniform(0.0, eta))
        op_i = operator_builder(eta_i)
        r = resesop_kaczmarz(
            operator=op_i,
            y=y,
            eta=eta_i,
            delta=delta,
            rho=rho,
            tau=tau,
            n_iter=n_iter,
        )
        recos.append(r)
    stacked = np.stack(recos, axis=0)
    mean_reco = stacked.mean(axis=0)
    std_reco = stacked.std(axis=0)
    if return_samples:
        return mean_reco, std_reco, stacked
    return mean_reco, std_reco


def combine_uncertainties(
    sigma_op: np.ndarray,
    sigma_inn: np.ndarray,
) -> np.ndarray:
    """Combine operator and learned post-processing standard deviations in quadrature."""
    s_op = np.asarray(sigma_op, dtype=np.float64)
    s_inn = np.asarray(sigma_inn, dtype=np.float64)
    return np.sqrt(s_op ** 2 + s_inn ** 2)


def evaluate_uq(
    reco: np.ndarray,
    sigma_total: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Compute reconstruction quality plus calibration, NLL, and error correlation."""
    metrics = compute_metrics(reco, gt, mask=mask)
    cal = uncertainty_calibration(reco, sigma_total, gt, eps=eps, mask=mask)
    nll = gaussian_nll(reco, sigma_total, gt, eps=eps, mask=mask)
    corr = uncertainty_error_correlation(reco, sigma_total, gt, mask=mask)
    out = {}
    out.update(metrics)
    out.update(cal)
    out["nll"] = nll
    out.update(corr)
    return out


def save_uncertainty_bundle(
    out_dir: str | Path,
    mean_reco: np.ndarray,
    sigma_op: np.ndarray,
    sigma_inn: Optional[np.ndarray] = None,
    sigma_total: Optional[np.ndarray] = None,
) -> Path:
    """Persist reconstruction alongside operator, iNN, and total uncertainty maps."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "reco_mean.npy", np.asarray(mean_reco, dtype=np.float32))
    np.save(d / "sigma_op.npy", np.asarray(sigma_op, dtype=np.float32))
    if sigma_inn is not None:
        np.save(d / "sigma_inn.npy", np.asarray(sigma_inn, dtype=np.float32))
    if sigma_total is None and sigma_inn is not None:
        sigma_total = combine_uncertainties(sigma_op, sigma_inn)
    if sigma_total is not None:
        np.save(d / "sigma_total.npy", np.asarray(sigma_total, dtype=np.float32))
    return d
