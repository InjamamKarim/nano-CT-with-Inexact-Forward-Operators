"""Sinogram truncation, eta_trunc estimation, and local-tomography RESESOP."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from common.operators_2d import LinearOperator2D
from track_b_pnp_unrolled.resesop_core import resesop_kaczmarz


def make_roi_mask(
    image_shape: Tuple[int, int],
    roi_radius_fraction: float = 0.5,
    center: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Create a circular boolean ROI mask inside the image."""
    h, w = image_shape
    if center is None:
        cy, cx = 0.5 * (h - 1), 0.5 * (w - 1)
    else:
        cy, cx = center
    radius = roi_radius_fraction * 0.5 * min(h, w)
    yy, xx = np.mgrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2


def make_detector_mask(
    n_detectors: int,
    roi_fraction: float = 0.5,
    center_offset: float = 0.0,
) -> np.ndarray:
    """Create a boolean detector mask keeping rays passing through the central ROI.

    Paper detector extents: parallel=363, fan=723.
    """
    half = 0.5 * (n_detectors - 1)
    coords = np.linspace(-half, half, n_detectors)
    cutoff = roi_fraction * half
    return np.abs(coords - center_offset) <= cutoff


def truncate_sinogram(
    sino: np.ndarray,
    detector_mask: np.ndarray,
    det_axis: int = 1,
) -> np.ndarray:
    """Zero out detector bins outside ``detector_mask``.

    Parameters
    ----------
    sino : np.ndarray
        2D sinogram array. Default assumes shape ``(n_angles, n_detectors)``
        (``det_axis=1``).
    detector_mask : np.ndarray of bool
        True where ROI rays fall.
    """
    s = np.asarray(sino, dtype=np.float64)
    m = np.asarray(detector_mask, dtype=bool)
    if s.ndim != 2:
        raise ValueError(f"Expected 2D sinogram, got shape {s.shape}.")
    if det_axis == 1:
        if m.shape[0] != s.shape[1]:
            raise ValueError(f"Mask length {m.shape[0]} != n_detectors {s.shape[1]}.")
        return s * m[np.newaxis, :]
    if det_axis == 0:
        if m.shape[0] != s.shape[0]:
            raise ValueError(f"Mask length {m.shape[0]} != n_detectors {s.shape[0]}.")
        return s * m[:, np.newaxis]
    raise ValueError(f"det_axis must be 0 or 1, got {det_axis}.")


def estimate_eta_trunc(
    y_full: np.ndarray,
    y_truncated: np.ndarray,
    x_ext_norm: Optional[float] = None,
    x_full: Optional[np.ndarray] = None,
    roi_mask: Optional[np.ndarray] = None,
    per_angle: bool = False,
    eps: float = 1e-8,
) -> float | np.ndarray:
    """Estimate truncation inexactness bound: eta_trunc ~= ||y_full - y_truncated|| / ||x_ext||.

    If ``x_ext_norm`` is omitted and both ``x_full`` and ``roi_mask`` are provided,
    ``||x_ext||`` is computed directly from pixels outside ``roi_mask``.
    """
    diff = np.asarray(y_full, dtype=np.float64) - np.asarray(y_truncated, dtype=np.float64)
    if x_ext_norm is None:
        if x_full is not None and roi_mask is not None:
            ext = np.asarray(x_full, dtype=np.float64)[~np.asarray(roi_mask, dtype=bool)]
            denom = float(np.linalg.norm(ext))
        else:
            denom = 1.0
    else:
        denom = float(x_ext_norm)
    denom = max(denom, eps)

    if per_angle:
        return np.linalg.norm(diff, axis=1) / denom
    return float(np.linalg.norm(diff) / denom)


def build_local_operator(
    full_operator: LinearOperator2D,
    detector_mask: np.ndarray,
) -> LinearOperator2D:
    """Restrict a 2D parallel/fan linear operator to rays inside ``detector_mask``."""
    n_angles, n_det = full_operator.proj_shape
    m = np.asarray(detector_mask, dtype=bool)
    if m.shape != (n_det,):
        raise ValueError(f"Expected detector_mask shape ({n_det},), got {m.shape}.")
    row_mask = np.tile(m, n_angles).astype(np.float32)
    from scipy import sparse

    diag = sparse.diags(row_mask, format="csr")
    local_mat = (diag @ full_operator.matrix).tocsr()
    return LinearOperator2D(
        matrix=local_mat,
        im_shape=full_operator.im_shape,
        proj_shape=full_operator.proj_shape,
    )


def run_local_tomo_resesop(
    operator_local: LinearOperator2D,
    y_truncated: np.ndarray,
    eta_motion: float | np.ndarray,
    eta_trunc: float | np.ndarray,
    delta: float = 0.001,
    rho: float = 1.0,
    tau: float = 1.00001,
    n_iter: int = 20,
    **kwargs,
) -> np.ndarray:
    """Run RESESOP-Kaczmarz with combined bound ``eta_combined = eta_motion + eta_trunc``."""
    eta_combined = np.asarray(eta_motion, dtype=np.float64) + np.asarray(
        eta_trunc, dtype=np.float64
    )
    return resesop_kaczmarz(
        operator=operator_local,
        y=y_truncated,
        eta=eta_combined,
        delta=delta,
        rho=rho,
        tau=tau,
        n_iter=n_iter,
        **kwargs,
    )
