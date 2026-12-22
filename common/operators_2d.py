"""Shared 2D forward/adjoint operators and synthetic nano-CT phantom generators."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import sparse
from skimage.transform import iradon


def build_parallel_2d_matrix(
    im_shape: Tuple[int, int],
    num_angles: int,
    num_detectors: Optional[int] = None,
    angles_rad: Optional[np.ndarray] = None,
    samples_per_pixel: float = 1.0,
) -> sparse.csr_matrix:
    """Build a sparse bilinear parallel-beam Radon transform matrix.

    Matrix shape is ``(num_angles * num_detectors, H * W)``, ordered as
    ``(angle_idx, det_idx)`` for rows and ``(row, col)`` for columns.
    """
    h, w = im_shape
    if num_detectors is None:
        num_detectors = int(np.ceil(np.hypot(h, w))) | 1
    if angles_rad is None:
        step = np.pi / num_angles
        angles_rad = np.linspace(0.5 * step, np.pi - 0.5 * step, num_angles)

    # Detector coordinate spans the image diagonal centered at 0
    diag = float(np.hypot(h, w))
    det_coords = np.linspace(-0.5 * diag, 0.5 * diag, num_detectors)
    n_t = max(int(np.ceil(diag * samples_per_pixel)), 2)
    t_vals = np.linspace(-0.5 * diag, 0.5 * diag, n_t)
    dt = float(t_vals[1] - t_vals[0])

    cx = 0.5 * (w - 1)
    cy = 0.5 * (h - 1)

    rows_list = []
    cols_list = []
    vals_list = []

    for a_idx, theta in enumerate(angles_rad):
        ct = float(np.cos(theta))
        st = float(np.sin(theta))
        # Ray r(s, t) = s * (cos, sin) + t * (-sin, cos)
        xs = cx + det_coords[:, None] * ct - t_vals[None, :] * st
        ys = cy + det_coords[:, None] * st + t_vals[None, :] * ct

        x0 = np.floor(xs).astype(np.int32)
        y0 = np.floor(ys).astype(np.int32)
        fx = xs - x0
        fy = ys - y0

        det_idx = np.broadcast_to(np.arange(num_detectors, dtype=np.int32)[:, None], xs.shape)
        row_idx = a_idx * num_detectors + det_idx

        for dx, dy, wx, wy in (
            (0, 0, 1.0 - fx, 1.0 - fy),
            (1, 0, fx, 1.0 - fy),
            (0, 1, 1.0 - fx, fy),
            (1, 1, fx, fy),
        ):
            xc = x0 + dx
            yc = y0 + dy
            valid = (xc >= 0) & (xc < w) & (yc >= 0) & (yc < h)
            if not np.any(valid):
                continue
            weight = (wx * wy)[valid] * dt
            nz = weight > 1e-12
            if not np.any(nz):
                continue
            rows_list.append(row_idx[valid][nz])
            cols_list.append((yc[valid][nz] * w + xc[valid][nz]).astype(np.int32))
            vals_list.append(weight[nz].astype(np.float32))

    if not rows_list:
        return sparse.csr_matrix((num_angles * num_detectors, h * w), dtype=np.float32)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    return sparse.csr_matrix(
        (vals, (rows, cols)),
        shape=(num_angles * num_detectors, h * w),
        dtype=np.float32,
    )


class LinearOperator2D:
    """Sparse-matrix-backed 2D tomographic operator with exact adjoint."""

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        im_shape: Tuple[int, int],
        proj_shape: Tuple[int, int],
    ) -> None:
        self.matrix = matrix.tocsr()
        self.matrix_t = self.matrix.T.tocsr()
        self.im_shape = im_shape
        self.proj_shape = proj_shape
        self.domain_shape = im_shape
        self.range_shape = proj_shape
        self._row_norm_sq = np.asarray(
            self.matrix.multiply(self.matrix).sum(axis=1)
        ).ravel().astype(np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        y = self.matrix @ np.asarray(x, dtype=np.float64).ravel()
        return y.reshape(self.proj_shape)

    def adjoint(self, y: np.ndarray) -> np.ndarray:
        x = self.matrix_t @ np.asarray(y, dtype=np.float64).ravel()
        return x.reshape(self.im_shape)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def estimate_norm_sq(self, n_iter: int = 20, seed: int = 0) -> float:
        """Estimate ``||A||_2^2`` via power iteration."""
        rng = np.random.default_rng(seed)
        x = rng.normal(size=self.im_shape)
        x /= np.linalg.norm(x) + 1e-12
        norm_sq = 0.0
        for _ in range(n_iter):
            y = self.forward(x)
            norm_sq = float(np.sum(y ** 2))
            x = self.adjoint(y)
            nrm = np.linalg.norm(x)
            if nrm < 1e-12:
                return 0.0
            x /= nrm
        return norm_sq


def build_parallel_2d_operator(
    im_shape: Tuple[int, int] = (32, 32),
    num_angles: int = 45,
    num_detectors: Optional[int] = None,
    angles_rad: Optional[np.ndarray] = None,
    samples_per_pixel: float = 1.0,
) -> LinearOperator2D:
    if num_detectors is None:
        num_detectors = int(np.ceil(np.hypot(*im_shape))) | 1
    mat = build_parallel_2d_matrix(
        im_shape=im_shape,
        num_angles=num_angles,
        num_detectors=num_detectors,
        angles_rad=angles_rad,
        samples_per_pixel=samples_per_pixel,
    )
    return LinearOperator2D(mat, im_shape=im_shape, proj_shape=(num_angles, num_detectors))


def fbp_2d(
    sinogram: np.ndarray,
    im_shape: Tuple[int, int],
    angles_deg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Reconstruct a 2D parallel-beam sinogram of shape ``(n_angles, n_det)`` via FBP."""
    sino = np.asarray(sinogram, dtype=np.float64)
    n_angles, _ = sino.shape
    if angles_deg is None:
        step = 180.0 / n_angles
        angles_deg = np.linspace(0.5 * step, 180.0 - 0.5 * step, n_angles)
    # skimage iradon expects (n_det, n_angles)
    reco = iradon(sino.T, theta=angles_deg, output_size=im_shape[0], circle=False)
    if reco.shape != im_shape:
        reco = reco[: im_shape[0], : im_shape[1]]
    return np.asarray(reco, dtype=np.float64)


def make_synthetic_phantom_2d(size: int = 64, seed: int = 0) -> np.ndarray:
    """Generate a synthetic nano-CT-style 2D phantom in ``[0, 1]``."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    cy = size * 0.5 + rng.uniform(-0.04, 0.04) * size
    cx = size * 0.5 + rng.uniform(-0.04, 0.04) * size
    ry = rng.uniform(0.26, 0.34) * size
    rx = rng.uniform(0.24, 0.32) * size
    img = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0).astype(np.float64)
    img *= rng.uniform(0.35, 0.55)

    for _ in range(3):
        fx = cx + rng.uniform(-0.4, 0.4) * rx
        fy = cy + rng.uniform(-0.4, 0.4) * ry
        frx = rng.uniform(0.06, 0.12) * size
        fry = rng.uniform(0.06, 0.12) * size
        mask = ((xx - fx) / frx) ** 2 + ((yy - fy) / fry) ** 2 <= 1.0
        img[mask] = rng.uniform(0.7, 0.95)
    return np.clip(img, 0.0, 1.0)
