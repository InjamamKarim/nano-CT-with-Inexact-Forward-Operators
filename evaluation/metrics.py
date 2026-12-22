"""Unified evaluation metrics for 2D/3D nano-CT reconstructions and UQ."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _align_crop(
    reco: np.ndarray,
    phantom: np.ndarray,
    crop_shape: Optional[Tuple[int, ...]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align array shapes (optionally cropping to ``crop_shape`` e.g. (255, 255))."""
    r = np.asarray(reco, dtype=np.float64).squeeze()
    p = np.asarray(phantom, dtype=np.float64).squeeze()
    if crop_shape is not None:
        slices = tuple(slice(0, s) for s in crop_shape)
        r = r[slices]
        p = p[slices]
    if r.shape != p.shape:
        # Handle common 256x256 network output vs 255x255 original phantom
        common = tuple(min(a, b) for a, b in zip(r.shape, p.shape))
        if all(abs(a - b) <= 1 for a, b in zip(r.shape, p.shape)):
            slices = tuple(slice(0, s) for s in common)
            r = r[slices]
            p = p[slices]
        else:
            raise ValueError(f"Shape mismatch: reco {r.shape} vs phantom {p.shape}")
    return r, p


def compute_metrics(
    reco: np.ndarray,
    phantom: np.ndarray,
    data_range: float = 1.0,
    mask: Optional[np.ndarray] = None,
    crop_shape: Optional[Tuple[int, ...]] = None,
) -> Dict[str, float]:
    """Compute PSNR and SSIM between a 2D or 3D reconstruction and ground truth.

    Parameters
    ----------
    reco, phantom : np.ndarray
        2D or 3D float arrays (typically in [0, 1]).
    data_range : float, default=1.0
        Dynamic range of the ground-truth data.
    mask : np.ndarray of bool, optional
        Region-of-interest mask (e.g. for local tomography). When given, PSNR is
        computed on masked voxels and SSIM is averaged over the masked region of
        the local SSIM map.
    crop_shape : tuple of int, optional
        Optional target shape (e.g. ``(255, 255)``) to crop padded outputs.
    """
    r, p = _align_crop(reco, phantom, crop_shape=crop_shape)
    win_size = min(7, min(p.shape))
    if win_size % 2 == 0:
        win_size -= 1
    win_size = max(win_size, 3)

    if mask is not None:
        m = np.asarray(mask, dtype=bool).squeeze()
        if crop_shape is not None:
            m = m[tuple(slice(0, s) for s in crop_shape)]
        if m.shape != p.shape:
            m = m[tuple(slice(0, s) for s in p.shape)]
        if not np.any(m):
            raise ValueError("ROI mask contains no True elements.")
        psnr = peak_signal_noise_ratio(p[m], r[m], data_range=data_range)
        _, ssim_map = structural_similarity(
            p, r, data_range=data_range, win_size=win_size, full=True
        )
        ssim = float(np.mean(ssim_map[m]))
    else:
        psnr = peak_signal_noise_ratio(p, r, data_range=data_range)
        ssim = structural_similarity(p, r, data_range=data_range, win_size=win_size)

    return {"PSNR": float(psnr), "SSIM": float(ssim)}


def evaluate_method(
    recos: Sequence[np.ndarray],
    phantoms: Sequence[np.ndarray],
    method_name: str,
    data_range: float = 1.0,
    mask: Optional[np.ndarray] = None,
    crop_shape: Optional[Tuple[int, ...]] = None,
    runtimes: Optional[Iterable[float]] = None,
) -> Dict[str, float | str]:
    """Evaluate a reconstruction method across a collection of samples.

    Parameters
    ----------
    recos, phantoms : array-like
        Sequences or arrays of shape ``(N, H, W)`` or ``(N, D, H, W)``.
    method_name : str
        Label recorded in the returned dict.
    """
    psnrs: List[float] = []
    ssims: List[float] = []
    for r, p in zip(recos, phantoms):
        m = compute_metrics(r, p, data_range=data_range, mask=mask, crop_shape=crop_shape)
        psnrs.append(m["PSNR"])
        ssims.append(m["SSIM"])

    if not psnrs:
        raise ValueError(f"No samples provided for method '{method_name}'.")

    result: Dict[str, float | str] = {
        "method": method_name,
        "n_samples": len(psnrs),
        "PSNR_mean": float(np.mean(psnrs)),
        "PSNR_std": float(np.std(psnrs)),
        "PSNR_min": float(np.min(psnrs)),
        "PSNR_max": float(np.max(psnrs)),
        "SSIM_mean": float(np.mean(ssims)),
        "SSIM_std": float(np.std(ssims)),
        "SSIM_min": float(np.min(ssims)),
        "SSIM_max": float(np.max(ssims)),
    }
    if runtimes is not None:
        rt = np.asarray(list(runtimes), dtype=np.float64)
        if rt.size > 0:
            result["runtime_mean_s"] = float(np.mean(rt))
            result["runtime_std_s"] = float(np.std(rt))
    return result


def fsc_curve(
    vol_reco: np.ndarray,
    vol_gt: np.ndarray,
    n_shells: int = 50,
    half_bit: bool = True,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3D Fourier Shell Correlation (FSC) between two volumes.

    Uses the standard van Heel & Schatz (2005) half-bit threshold criterion:
        T_halfbit(n) = (0.2071 + 1.9102 / sqrt(n)) / (1.2071 + 0.9102 / sqrt(n))
    where ``n`` is the number of independent Fourier voxels in the shell.

    Parameters
    ----------
    vol_reco, vol_gt : np.ndarray
        3D real-valued arrays of identical shape.
    n_shells : int, default=50
        Number of radial frequency shells spanning ``[0, 0.5]`` cycles/voxel.
    half_bit : bool, default=True
        When True, also return the half-bit threshold array.

    Returns
    -------
    frequencies : np.ndarray, shape (n_shells,)
        Normalized radial frequency bin centers (0 to 0.5 cycles/voxel).
    fsc_values : np.ndarray, shape (n_shells,)
        FSC value per shell in ``[-1, 1]`` (NaN if a shell is empty).
    half_bit_threshold : np.ndarray, shape (n_shells,), optional
        Returned only when ``half_bit=True``.
    """
    v1 = np.asarray(vol_reco, dtype=np.float64)
    v2 = np.asarray(vol_gt, dtype=np.float64)
    if v1.shape != v2.shape or v1.ndim != 3:
        raise ValueError(f"Expected two identical 3D volumes, got {v1.shape} and {v2.shape}.")

    f1 = np.fft.fftshift(np.fft.fftn(v1))
    f2 = np.fft.fftshift(np.fft.fftn(v2))

    # Normalized frequency coordinates in [-0.5, 0.5] cycles/voxel
    coords = [np.fft.fftshift(np.fft.fftfreq(s)) for s in v1.shape]
    gz, gy, gx = np.meshgrid(*coords, indexing="ij")
    radius = np.sqrt(gz ** 2 + gy ** 2 + gx ** 2)

    edges = np.linspace(0.0, 0.5, n_shells + 1)
    frequencies = 0.5 * (edges[:-1] + edges[1:])
    fsc_values = np.full(n_shells, np.nan, dtype=np.float64)
    thresholds = np.full(n_shells, np.nan, dtype=np.float64)

    cross = f1 * np.conj(f2)
    pow1 = np.abs(f1) ** 2
    pow2 = np.abs(f2) ** 2

    for k in range(n_shells):
        low, high = edges[k], edges[k + 1]
        if k == n_shells - 1:
            shell = (radius >= low) & (radius <= high)
        else:
            shell = (radius >= low) & (radius < high)
        n_vox = int(np.sum(shell))
        if n_vox == 0:
            continue
        denom = np.sqrt(np.sum(pow1[shell]) * np.sum(pow2[shell]))
        if denom > 0.0:
            fsc_values[k] = float(np.real(np.sum(cross[shell])) / denom)
        else:
            fsc_values[k] = 0.0
        # Account for Hermitian symmetry of real-valued volume FFTs (~n_vox / 2 independent samples)
        n_eff = max(n_vox / 2.0, 1.0)
        sq = np.sqrt(n_eff)
        thresholds[k] = (0.2071 + 1.9102 / sq) / (1.2071 + 0.9102 / sq)

    if half_bit:
        return frequencies, fsc_values, thresholds
    return frequencies, fsc_values


def fsc_resolution(
    frequencies: np.ndarray,
    fsc_values: np.ndarray,
    threshold: np.ndarray | float,
) -> float:
    """Estimate resolution cutoff frequency where FSC first drops below threshold."""
    freqs = np.asarray(frequencies, dtype=np.float64)
    vals = np.asarray(fsc_values, dtype=np.float64)
    thresh = np.broadcast_to(np.asarray(threshold, dtype=np.float64), vals.shape)

    valid = ~np.isnan(vals) & ~np.isnan(thresh)
    if not np.any(valid):
        return float("nan")
    freqs = freqs[valid]
    vals = vals[valid]
    thresh = thresh[valid]

    below = np.where(vals < thresh)[0]
    if below.size == 0:
        return float(freqs[-1])
    idx = int(below[0])
    if idx == 0:
        return float(freqs[0])
    # Linear interpolation between idx-1 and idx
    y0, y1 = vals[idx - 1] - thresh[idx - 1], vals[idx] - thresh[idx]
    if y0 == y1:
        return float(freqs[idx])
    frac = y0 / (y0 - y1)
    return float(freqs[idx - 1] + frac * (freqs[idx] - freqs[idx - 1]))


def uncertainty_calibration(
    reco: np.ndarray,
    sigma: np.ndarray,
    gt: np.ndarray,
    eps: float = 1e-8,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Fraction of ground-truth pixels within 1/2/3 sigma intervals."""
    r = np.asarray(reco, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        r, s, g = r[m], s[m], g[m]
    z = np.abs(r - g) / (np.maximum(s, 0.0) + eps)
    return {
        "within_1sigma": float(np.mean(z < 1.0)),
        "within_2sigma": float(np.mean(z < 2.0)),
        "within_3sigma": float(np.mean(z < 3.0)),
        "mean_z_score": float(np.mean(z)),
    }


def gaussian_nll(
    reco: np.ndarray,
    sigma: np.ndarray,
    gt: np.ndarray,
    eps: float = 1e-8,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Mean Gaussian negative log-likelihood of ground truth under N(reco, sigma^2)."""
    r = np.asarray(reco, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        r, s, g = r[m], s[m], g[m]
    var = np.maximum(s, eps) ** 2
    nll = 0.5 * (np.log(2.0 * np.pi * var) + ((g - r) ** 2) / var)
    return float(np.mean(nll))


def uncertainty_error_correlation(
    reco: np.ndarray,
    sigma: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Pearson and Spearman correlation between predicted sigma and |reco - gt|."""
    r = np.asarray(reco, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        r, s, g = r[m], s[m], g[m]
    err = np.abs(r - g).ravel()
    sig = s.ravel()
    if np.std(err) == 0.0 or np.std(sig) == 0.0:
        return {"pearson_r": float("nan"), "spearman_rho": float("nan")}
    pr, _ = pearsonr(sig, err)
    sr, _ = spearmanr(sig, err)
    return {"pearson_r": float(pr), "spearman_rho": float(sr)}
