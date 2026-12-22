"""Split and Mondrian-stratified conformal prediction with finite-sample guarantees."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact split-conformal quantile at level ceil((n + 1) * (1 - alpha)) / n.

    Guarantees marginal coverage P(Y in C(X)) >= 1 - alpha under exchangeability.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    s = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    n = s.size
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty score array.")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(s[k - 1])


def _compute_scores(
    x_hat: np.ndarray,
    sigma_hat: np.ndarray,
    x_gt: np.ndarray,
    mode: str,
    eps: float,
) -> np.ndarray:
    xh = np.asarray(x_hat, dtype=np.float64)
    sh = np.maximum(np.asarray(sigma_hat, dtype=np.float64), 0.0)
    xg = np.asarray(x_gt, dtype=np.float64)
    if xh.shape != xg.shape or sh.shape != xg.shape:
        raise ValueError(f"Shape mismatch: x_hat={xh.shape}, sigma_hat={sh.shape}, x_gt={xg.shape}")
    if mode == "l2_global":
        # Exact formula from Step 4.1: ||x_hat - x_gt||_2 / (mean(sigma_hat) + eps)
        axes = tuple(range(1, xh.ndim))
        err_l2 = np.sqrt(np.sum((xh - xg) ** 2, axis=axes))
        scale = np.mean(sh, axis=axes) + eps
        return err_l2 / scale
    if mode == "pixelwise_max":
        axes = tuple(range(1, xh.ndim))
        z = np.abs(xh - xg) / (sh + eps)
        return np.max(z, axis=axes)
    if mode == "pixelwise_marginal":
        return (np.abs(xh - xg) / (sh + eps)).ravel()
    raise ValueError(
        f"Unknown conformal mode '{mode}'. Use 'l2_global', 'pixelwise_max', or 'pixelwise_marginal'."
    )


class SplitConformalCalibrator:
    """Distribution-free split conformal calibrator for imaging posteriors."""

    def __init__(self, alpha: float = 0.1, mode: str = "l2_global", eps: float = 1e-8) -> None:
        self.alpha = float(alpha)
        self.mode = mode
        self.eps = float(eps)
        self.q_hat: Optional[float] = None
        self.n_cal: int = 0

    def fit(self, x_hat: np.ndarray, sigma_hat: np.ndarray, x_gt: np.ndarray) -> float:
        scores = _compute_scores(x_hat, sigma_hat, x_gt, mode=self.mode, eps=self.eps)
        self.q_hat = finite_sample_quantile(scores, self.alpha)
        self.n_cal = int(np.asarray(x_hat).shape[0])
        return self.q_hat

    def predict_radius(self, sigma_hat: np.ndarray) -> np.ndarray:
        """Return conformalized radius / half-width ``q_hat * (sigma_hat + eps)``."""
        if self.q_hat is None:
            raise RuntimeError("Calibrator must be fitted before calling predict_radius.")
        sh = np.maximum(np.asarray(sigma_hat, dtype=np.float64), 0.0)
        if self.mode == "l2_global":
            axes = tuple(range(1, sh.ndim))
            return self.q_hat * (np.mean(sh, axis=axes) + self.eps)
        return self.q_hat * (sh + self.eps)

    def evaluate(
        self, x_hat: np.ndarray, sigma_hat: np.ndarray, x_gt: np.ndarray
    ) -> Dict[str, float]:
        if self.q_hat is None:
            raise RuntimeError("Calibrator must be fitted before calling evaluate.")
        xh = np.asarray(x_hat, dtype=np.float64)
        sh = np.maximum(np.asarray(sigma_hat, dtype=np.float64), 0.0)
        xg = np.asarray(x_gt, dtype=np.float64)
        if self.mode == "l2_global":
            axes = tuple(range(1, xh.ndim))
            err = np.sqrt(np.sum((xh - xg) ** 2, axis=axes))
            rad = self.predict_radius(sh)
            covered = err <= rad
            width = 2.0 * rad
        elif self.mode == "pixelwise_max":
            axes = tuple(range(1, xh.ndim))
            rad = self.predict_radius(sh)
            covered = np.all(np.abs(xh - xg) <= rad, axis=axes)
            width = 2.0 * rad
        else:
            rad = self.predict_radius(sh)
            covered = np.abs(xh - xg) <= rad
            width = 2.0 * rad
        return {
            "target_coverage": 1.0 - self.alpha,
            "empirical_coverage": float(np.mean(covered)),
            "mean_interval_width": float(np.mean(width)),
            "q_hat": float(self.q_hat),
            "n_cal": float(self.n_cal),
        }


class MondrianConformalCalibrator:
    """Conformal prediction stratified by estimated operator error ``eta_hat_post``."""

    def __init__(
        self,
        alpha: float = 0.1,
        n_strata: int = 3,
        mode: str = "pixelwise_marginal",
        eps: float = 1e-8,
    ) -> None:
        self.alpha = float(alpha)
        self.n_strata = int(n_strata)
        self.mode = mode
        self.eps = float(eps)
        self.bin_edges: Optional[np.ndarray] = None
        self.calibrators: List[SplitConformalCalibrator] = []
        self.fallback: Optional[SplitConformalCalibrator] = None

    def _assign_strata(self, eta_vals: np.ndarray) -> np.ndarray:
        if self.bin_edges is None:
            raise RuntimeError("Mondrian calibrator has not been fitted.")
        # Interior edges split into n_strata bins: 0 .. n_strata-1
        interior = self.bin_edges[1:-1]
        return np.digitize(np.asarray(eta_vals, dtype=np.float64), interior, right=False)

    def fit(
        self,
        x_hat: np.ndarray,
        sigma_hat: np.ndarray,
        x_gt: np.ndarray,
        eta_hat_post: np.ndarray,
    ) -> List[float]:
        etas = np.asarray(eta_hat_post, dtype=np.float64)
        self.bin_edges = np.quantile(etas, np.linspace(0.0, 1.0, self.n_strata + 1))
        strata = self._assign_strata(etas)

        self.fallback = SplitConformalCalibrator(alpha=self.alpha, mode=self.mode, eps=self.eps)
        self.fallback.fit(x_hat, sigma_hat, x_gt)

        self.calibrators = []
        qs: List[float] = []
        for g in range(self.n_strata):
            mask = strata == g
            cal = SplitConformalCalibrator(alpha=self.alpha, mode=self.mode, eps=self.eps)
            if np.any(mask):
                qs.append(cal.fit(x_hat[mask], sigma_hat[mask], x_gt[mask]))
            else:
                cal.q_hat = self.fallback.q_hat
                cal.n_cal = 0
                qs.append(float(cal.q_hat))
            self.calibrators.append(cal)
        return qs

    def evaluate(
        self,
        x_hat: np.ndarray,
        sigma_hat: np.ndarray,
        x_gt: np.ndarray,
        eta_hat_post: np.ndarray,
    ) -> Dict[str, object]:
        strata = self._assign_strata(eta_hat_post)
        per_stratum: Dict[str, Dict[str, float]] = {}
        all_cov: List[np.ndarray] = []
        all_width: List[np.ndarray] = []

        xh = np.asarray(x_hat, dtype=np.float64)
        sh = np.maximum(np.asarray(sigma_hat, dtype=np.float64), 0.0)
        xg = np.asarray(x_gt, dtype=np.float64)

        for g in range(self.n_strata):
            mask = strata == g
            if not np.any(mask):
                continue
            cal = self.calibrators[g]
            res = cal.evaluate(xh[mask], sh[mask], xg[mask])
            res["n_test"] = float(np.sum(mask))
            per_stratum[f"stratum_{g}"] = res

            rad = cal.predict_radius(sh[mask])
            if self.mode == "l2_global":
                axes = tuple(range(1, xh.ndim))
                err = np.sqrt(np.sum((xh[mask] - xg[mask]) ** 2, axis=axes))
                all_cov.append((err <= rad).astype(np.float64))
                all_width.append((2.0 * rad).ravel())
            elif self.mode == "pixelwise_max":
                axes = tuple(range(1, xh.ndim))
                all_cov.append(np.all(np.abs(xh[mask] - xg[mask]) <= rad, axis=axes).astype(np.float64))
                all_width.append((2.0 * rad).ravel())
            else:
                all_cov.append((np.abs(xh[mask] - xg[mask]) <= rad).astype(np.float64).ravel())
                all_width.append((2.0 * rad).ravel())

        return {
            "target_coverage": 1.0 - self.alpha,
            "overall_coverage": float(np.mean(np.concatenate(all_cov))) if all_cov else float("nan"),
            "mean_interval_width": float(np.mean(np.concatenate(all_width))) if all_width else float("nan"),
            "per_stratum": per_stratum,
        }


def compare_conformal_vs_heuristic(
    x_hat_cal: np.ndarray,
    sigma_cal: np.ndarray,
    x_gt_cal: np.ndarray,
    x_hat_test: np.ndarray,
    sigma_test: np.ndarray,
    x_gt_test: np.ndarray,
    alpha: float = 0.1,
    heuristic_k: float = 1.0,
) -> Dict[str, object]:
    """Compare pixel-wise conformal intervals against heuristic ``±k*sigma`` intervals."""
    cal = SplitConformalCalibrator(alpha=alpha, mode="pixelwise_marginal")
    cal.fit(x_hat_cal, sigma_cal, x_gt_cal)
    conf_res = cal.evaluate(x_hat_test, sigma_test, x_gt_test)

    xh = np.asarray(x_hat_test, dtype=np.float64)
    sh = np.maximum(np.asarray(sigma_test, dtype=np.float64), 0.0)
    xg = np.asarray(x_gt_test, dtype=np.float64)
    heur_rad = heuristic_k * sh
    heur_cov = float(np.mean(np.abs(xh - xg) <= heur_rad))
    heur_width = float(np.mean(2.0 * heur_rad))

    width_diff_pct = 100.0 * (heur_width - conf_res["mean_interval_width"]) / max(heur_width, 1e-12)
    summary = (
        f"At the {int(round((1 - alpha) * 100))}% conformal coverage level "
        f"(n_cal={cal.n_cal}), conformal sets achieve "
        f"{100 * conf_res['empirical_coverage']:.1f}% empirical coverage "
        f"(mean width {conf_res['mean_interval_width']:.4f}, q_hat={conf_res['q_hat']:.3f}), "
        f"vs heuristic ±{heuristic_k:g}σ coverage of {100 * heur_cov:.1f}% "
        f"(mean width {heur_width:.4f})."
    )
    return {
        "conformal": conf_res,
        "heuristic_k": heuristic_k,
        "heuristic_coverage": heur_cov,
        "heuristic_mean_width": heur_width,
        "width_reduction_pct": float(width_diff_pct),
        "summary": summary,
    }
