"""3D forward/adjoint operators (ODL + pure NumPy/SciPy) and 3D motion model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import affine_transform

from common.operators_2d import build_parallel_2d_matrix


def build_odl_parallel_3d_operator(
    vol_shape: Tuple[int, int, int] = (256, 256, 256),
    num_angles: int = 360,
    det_shape: Tuple[int, int] = (256, 256),
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
):
    """Create a 3D ODL parallel-beam RayTransform (requires ``odl``)."""
    try:
        import odl  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "odl is not installed in this environment. Use Parallel3DOperator "
            "for pure NumPy/SciPy 3D experiments or install odl/astra-toolbox."
        ) from exc

    d, h, w = vol_shape
    space = odl.uniform_discr(
        min_pt=[-d / 2, -h / 2, -w / 2],
        max_pt=[d / 2, h / 2, w / 2],
        shape=vol_shape,
        dtype="float32",
    )
    angle_partition = odl.uniform_partition(0.0, np.pi, num_angles)
    det_u, det_v = det_shape
    detector_partition = odl.uniform_partition(
        [-det_u / 2, -det_v / 2],
        [det_u / 2, det_v / 2],
        list(det_shape),
    )
    geometry = odl.tomo.Parallel3dAxisGeometry(
        angle_partition, detector_partition, axis=list(axis)
    )
    return odl.tomo.RayTransform(space, geometry)


def build_odl_cone_3d_operator(
    vol_shape: Tuple[int, int, int] = (256, 256, 256),
    num_angles: int = 360,
    det_shape: Tuple[int, int] = (256, 256),
    src_radius: float = 500.0,
    det_radius: float = 500.0,
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
):
    """Create a 3D ODL cone-beam RayTransform (requires ``odl``)."""
    try:
        import odl  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "odl is not installed in this environment. Install odl/astra-toolbox "
            "to use 3D cone-beam RayTransform."
        ) from exc

    d, h, w = vol_shape
    space = odl.uniform_discr(
        min_pt=[-d / 2, -h / 2, -w / 2],
        max_pt=[d / 2, h / 2, w / 2],
        shape=vol_shape,
        dtype="float32",
    )
    angle_partition = odl.uniform_partition(0.0, 2.0 * np.pi, num_angles)
    det_u, det_v = det_shape
    detector_partition = odl.uniform_partition(
        [-det_u / 2, -det_v / 2],
        [det_u / 2, det_v / 2],
        list(det_shape),
    )
    geometry = odl.tomo.ConeBeamGeometry(
        angle_partition,
        detector_partition,
        src_radius=src_radius,
        det_radius=det_radius,
        axis=list(axis),
    )
    return odl.tomo.RayTransform(space, geometry)


def rotation_matrix_3d(rx: float, ry: float, rz: float) -> np.ndarray:
    """Construct a 3x3 SO(3) rotation matrix R = Rz(rz) @ Ry(ry) @ Rx(rx)."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def apply_rigid_transform_3d(
    volume: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    order: int = 1,
) -> np.ndarray:
    """Apply 3D rigid transformation (rotation around volume center + translation)."""
    vol = np.asarray(volume, dtype=np.float64)
    center = 0.5 * (np.asarray(vol.shape, dtype=np.float64) - 1.0)
    # Inverse mapping for scipy.ndimage.affine_transform: x_in = R^T (x_out - c - t) + c
    inv_r = np.asarray(rotation, dtype=np.float64).T
    t = np.asarray(translation, dtype=np.float64)
    offset = center - inv_r @ (center + t)
    return affine_transform(vol, matrix=inv_r, offset=offset, order=order, mode="constant", cval=0.0)


@dataclass
class MotionTrajectory3D:
    """Per-angle 3D rotations and translations."""

    rotations: np.ndarray     # shape (num_angles, 3, 3)
    translations: np.ndarray  # shape (num_angles, 3)
    euler_angles: np.ndarray  # shape (num_angles, 3)


class MotionModel3D:
    """3D extension of the paper's dampened-sinusoid + Gaussian noise motion model."""

    def __init__(
        self,
        num_angles: int,
        max_shift_voxels: float = 1.5,
        rotation_std_rad: float = 0.01,
        translation_noise_std: float = 0.1,
        num_waves: int = 8,
        seed: int = 42,
    ) -> None:
        self.num_angles = num_angles
        self.max_shift_voxels = max_shift_voxels
        self.rotation_std_rad = rotation_std_rad
        self.translation_noise_std = translation_noise_std
        self.num_waves = num_waves
        self.seed = seed

    def sample(self) -> MotionTrajectory3D:
        """Sample per-angle SO(3) rotations and 3D translation vectors."""
        rng = np.random.default_rng(self.seed)
        k = self.num_angles
        trans = np.zeros((k, 3), dtype=np.float64)
        for axis in range(3):
            wave_sum = np.zeros(k, dtype=np.float64)
            for _ in range(self.num_waves):
                start = int(rng.integers(0, max(k - 1, 1)))
                amp = rng.normal(0.0, 0.4 * self.max_shift_voxels)
                freq = rng.uniform(0.05, 0.15)
                damp = rng.uniform(0.01, 0.08)
                t = np.arange(k - start, dtype=np.float64)
                wave_sum[start:] += amp * np.sin(freq * t) * np.exp(-damp * t)
            wave_sum += rng.normal(0.0, self.translation_noise_std, size=k)
            peak = float(np.max(np.abs(wave_sum)))
            if peak > self.max_shift_voxels and peak > 0.0:
                wave_sum *= self.max_shift_voxels / peak
            trans[:, axis] = wave_sum

        euler = rng.normal(0.0, self.rotation_std_rad, size=(k, 3))
        rotations = np.asarray(
            [rotation_matrix_3d(rx, ry, rz) for rx, ry, rz in euler],
            dtype=np.float64,
        )
        return MotionTrajectory3D(rotations=rotations, translations=trans, euler_angles=euler)


class Parallel3DOperator:
    """Axis-aligned 3D parallel-beam operator with exact algebraic adjoint.

    Applies a shared 2D sparse Radon matrix across every axial slice ``z``.
    Shape conventions:
      - volume: ``(D, H, W)``
      - projections: ``(num_angles, D, num_detectors)``
    """

    def __init__(
        self,
        vol_shape: Tuple[int, int, int] = (16, 32, 32),
        num_angles: int = 36,
        num_detectors: Optional[int] = None,
    ) -> None:
        self.vol_shape = vol_shape
        d, h, w = vol_shape
        self.num_angles = num_angles
        if num_detectors is None:
            num_detectors = int(np.ceil(np.hypot(h, w))) | 1
        self.num_detectors = num_detectors
        self.domain_shape = vol_shape
        self.range_shape = (num_angles, d, num_detectors)
        self._slice_matrix = build_parallel_2d_matrix(
            im_shape=(h, w),
            num_angles=num_angles,
            num_detectors=num_detectors,
        )
        self._slice_matrix_t = self._slice_matrix.T.tocsr()

    def forward(self, volume: np.ndarray) -> np.ndarray:
        """Project volume ``(D, H, W)`` to ``(num_angles, D, num_detectors)``."""
        d, h, w = self.vol_shape
        vol = np.asarray(volume, dtype=np.float64).reshape(d, h * w)
        # (num_angles * num_det, H*W) @ (H*W, D) -> (num_angles * num_det, D)
        proj = self._slice_matrix @ vol.T
        proj = proj.reshape(self.num_angles, self.num_detectors, d)
        return np.transpose(proj, (0, 2, 1))

    def adjoint(self, projections: np.ndarray) -> np.ndarray:
        """Exact adjoint backprojection from ``(num_angles, D, num_detectors)`` to ``(D, H, W)``."""
        d, h, w = self.vol_shape
        proj = np.asarray(projections, dtype=np.float64)
        proj = np.transpose(proj, (0, 2, 1)).reshape(self.num_angles * self.num_detectors, d)
        vol = (self._slice_matrix_t @ proj).T
        return vol.reshape(d, h, w)

    def forward_with_motion(
        self, volume: np.ndarray, trajectory: MotionTrajectory3D
    ) -> np.ndarray:
        """Simulate motion-corrupted 3D projections using per-angle rigid transforms."""
        d, h, w = self.vol_shape
        sino = np.zeros(self.range_shape, dtype=np.float64)
        for a_idx in range(self.num_angles):
            moved = apply_rigid_transform_3d(
                volume, trajectory.rotations[a_idx], trajectory.translations[a_idx]
            )
            row_start = a_idx * self.num_detectors
            row_end = row_start + self.num_detectors
            a_mat = self._slice_matrix[row_start:row_end]
            sino[a_idx] = (a_mat @ moved.reshape(d, h * w).T).T
        return sino

    def estimate_motion_eta(
        self, volume: np.ndarray, trajectory: MotionTrajectory3D
    ) -> np.ndarray:
        """Compute oracle per-angle max error ``eta[angle]`` vs unperturbed projection."""
        clean = self.forward(volume)
        perturbed = self.forward_with_motion(volume, trajectory)
        diff = np.abs(perturbed - clean)
        return np.max(diff, axis=(1, 2))


def make_synthetic_phantom_3d(
    shape: Tuple[int, int, int] = (24, 32, 32), seed: int = 0
) -> np.ndarray:
    """Create a 3D ellipsoid phantom with embedded high-contrast spheres."""
    rng = np.random.default_rng(seed)
    d, h, w = shape
    zz, yy, xx = np.mgrid[:d, :h, :w]
    cz, cy, cx = 0.5 * (d - 1), 0.5 * (h - 1), 0.5 * (w - 1)
    rz, ry, rx = 0.36 * d, 0.32 * h, 0.30 * w
    vol = (((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0).astype(
        np.float64
    ) * 0.45
    for _ in range(4):
        fz = cz + rng.uniform(-0.35, 0.35) * rz
        fy = cy + rng.uniform(-0.35, 0.35) * ry
        fx = cx + rng.uniform(-0.35, 0.35) * rx
        fr = rng.uniform(0.08, 0.14) * min(shape)
        mask = (zz - fz) ** 2 + (yy - fy) ** 2 + (xx - fx) ** 2 <= fr ** 2
        vol[mask] = rng.uniform(0.75, 0.98)
    return np.clip(vol, 0.0, 1.0)
