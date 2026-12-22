"""Paired operator-error dataset generation parameterized by low-dim latent z_A."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from common.operators_2d import (
    LinearOperator2D,
    build_parallel_2d_matrix,
    build_parallel_2d_operator,
    make_synthetic_phantom_2d,
)


@dataclass
class OperatorErrorSample:
    """Single paired observation ``(y_delta, z_A, A(z_A), ||Delta A_true||)``."""

    phantom: np.ndarray
    y_delta: np.ndarray
    z_true: np.ndarray
    operator_true: LinearOperator2D
    delta_a_norm: float
    motion_magnitude: float


def compute_matrix_diff_norm(
    op_a: LinearOperator2D,
    op_b: LinearOperator2D,
    mode: str = "fro",
    n_power_iter: int = 15,
    seed: int = 0,
) -> float:
    """Compute ``||A_a - A_b||`` (Frobenius or spectral operator norm)."""
    diff = (op_a.matrix - op_b.matrix).tocsr()
    if mode == "fro":
        return float(np.sqrt(diff.multiply(diff).sum()))
    if mode == "spectral":
        rng = np.random.default_rng(seed)
        x = rng.normal(size=diff.shape[1])
        x /= np.linalg.norm(x) + 1e-12
        val = 0.0
        diff_t = diff.T.tocsr()
        for _ in range(n_power_iter):
            y = diff @ x
            val = float(np.linalg.norm(y))
            if val < 1e-12:
                return 0.0
            x = diff_t @ y
            nrm = np.linalg.norm(x)
            if nrm < 1e-12:
                return 0.0
            x /= nrm
        return val
    raise ValueError(f"Unknown norm mode '{mode}'. Use 'fro' or 'spectral'.")


class MotionOperatorFamily:
    """Low-dimensional parametric family ``A(z_A) = A_nominal + Delta A(z_A)``.

    ``z_A`` has ``latent_dim`` components controlling smooth per-angle angular
    drift/jitter (e.g., global offset, low-order Fourier/sinusoidal vibration modes).
    """

    def __init__(
        self,
        im_shape: Tuple[int, int] = (24, 24),
        num_angles: int = 24,
        num_detectors: int | None = None,
        latent_dim: int = 4,
        max_angle_err_rad: float = 0.08,
    ) -> None:
        self.im_shape = im_shape
        self.num_angles = num_angles
        if num_detectors is None:
            num_detectors = int(np.ceil(np.hypot(*im_shape))) | 1
        self.num_detectors = num_detectors
        self.latent_dim = latent_dim
        self.max_angle_err_rad = max_angle_err_rad

        step = np.pi / num_angles
        self.base_angles = np.linspace(0.5 * step, np.pi - 0.5 * step, num_angles)
        self.nominal_operator = build_parallel_2d_operator(
            im_shape=im_shape,
            num_angles=num_angles,
            num_detectors=num_detectors,
            angles_rad=self.base_angles,
        )
        # Smooth basis functions over projection angle index (shape: latent_dim, num_angles)
        t = np.linspace(0.0, 1.0, num_angles)
        basis = [np.ones_like(t)]
        for k in range(1, latent_dim):
            if k % 2 == 1:
                freq = (k + 1) // 2
                basis.append(np.sin(2.0 * np.pi * freq * t))
            else:
                freq = k // 2
                basis.append(np.cos(2.0 * np.pi * freq * t))
        self.basis = np.asarray(basis[:latent_dim], dtype=np.float64)

    def angle_perturbations(self, z_a: np.ndarray) -> np.ndarray:
        """Map latent motion coordinates ``z_A`` to per-angle errors (radians)."""
        z = np.asarray(z_a, dtype=np.float64).reshape(-1)
        if z.shape[0] != self.latent_dim:
            raise ValueError(f"Expected latent dim {self.latent_dim}, got {z.shape[0]}.")
        return self.max_angle_err_rad * (z @ self.basis)

    def build_operator(self, z_a: np.ndarray) -> LinearOperator2D:
        """Construct the perturbed operator ``A(z_A)``."""
        angles = self.base_angles + self.angle_perturbations(z_a)
        mat = build_parallel_2d_matrix(
            im_shape=self.im_shape,
            num_angles=self.num_angles,
            num_detectors=self.num_detectors,
            angles_rad=angles,
        )
        return LinearOperator2D(
            matrix=mat,
            im_shape=self.im_shape,
            proj_shape=(self.num_angles, self.num_detectors),
        )

    def sample_z(
        self,
        rng: np.random.Generator,
        scale: float = 0.6,
    ) -> np.ndarray:
        """Sample a latent motion trajectory vector ``z_A ~ N(0, scale^2 I)``."""
        return rng.normal(0.0, scale, size=(self.latent_dim,)).astype(np.float64)


def generate_operator_error_dataset(
    family: MotionOperatorFamily,
    n_samples: int = 80,
    noise_std: float = 0.01,
    motion_scales: Tuple[float, float] = (0.15, 0.9),
    norm_mode: str = "fro",
    seed: int = 0,
) -> List[OperatorErrorSample]:
    """Generate paired ``(y_delta, z_A, A(z_A), ||Delta A_true||)`` samples."""
    rng = np.random.default_rng(seed)
    samples: List[OperatorErrorSample] = []
    for i in range(n_samples):
        phantom = make_synthetic_phantom_2d(size=family.im_shape[0], seed=seed * 1000 + i)
        scale = float(rng.uniform(motion_scales[0], motion_scales[1]))
        z_true = family.sample_z(rng, scale=scale)
        op_true = family.build_operator(z_true)
        y_clean = op_true.forward(phantom)
        y_delta = y_clean + rng.normal(0.0, noise_std, size=y_clean.shape)
        da_norm = compute_matrix_diff_norm(op_true, family.nominal_operator, mode=norm_mode)
        samples.append(
            OperatorErrorSample(
                phantom=phantom,
                y_delta=y_delta,
                z_true=z_true,
                operator_true=op_true,
                delta_a_norm=da_norm,
                motion_magnitude=float(np.linalg.norm(z_true)),
            )
        )
    return samples
