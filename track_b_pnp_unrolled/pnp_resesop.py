"""Plug-and-Play RESESOP-Kaczmarz integrating learned denoisers into the loop."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np

from common.operators_2d import LinearOperator2D
from evaluation.metrics import compute_metrics
from track_b_pnp_unrolled.resesop_core import ResesopState, resesop_stripe_projection


def pnp_resesop(
    operator: LinearOperator2D,
    y: np.ndarray,
    eta: float | np.ndarray,
    delta: float | np.ndarray = 0.001,
    rho: float = 1.0,
    denoiser: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    n_iter: int = 20,
    tau: float = 1.00001,
    two_directions: bool = True,
    non_negative: bool = True,
    relaxation: float = 1.0,
    denoiser_freq: int = 1,
    x0: Optional[np.ndarray] = None,
    track_history: bool = False,
    gt: Optional[np.ndarray] = None,
):
    """Run Plug-and-Play RESESOP-Kaczmarz: x_{n+1} = D_theta(P_stripe(x_n)).

    Parameters
    ----------
    relaxation : float, default=1.0
        Blending weight in ``(0, 1]`` between stripe projection and denoiser:
        ``x = (1 - relaxation) * x_proj + relaxation * denoiser(x_proj)``.
    denoiser_freq : int, default=1
        Apply ``denoiser`` every ``denoiser_freq`` iterations.
    """
    x = (
        np.zeros(operator.domain_shape, dtype=np.float64)
        if x0 is None
        else np.asarray(x0, dtype=np.float64).copy()
    )
    state = ResesopState()
    history: List[Dict[str, float]] = []

    for n in range(n_iter):
        # Existing RESESOP stripe projection step
        x_proj, state = resesop_stripe_projection(
            x=x,
            operator=operator,
            y=y,
            eta=eta,
            delta=delta,
            rho=rho,
            tau=tau,
            two_directions=two_directions,
            non_negative=non_negative,
            state=state,
        )
        # Learned prior step
        if denoiser is not None and ((n + 1) % denoiser_freq == 0):
            x_den = np.asarray(denoiser(x_proj), dtype=np.float64)
            x = (1.0 - relaxation) * x_proj + relaxation * x_den
            if non_negative:
                x = np.maximum(x, 0.0)
        else:
            x = x_proj

        if track_history:
            rec: Dict[str, float] = {
                "iter": float(n + 1),
                "n_updates": float(state.n_updates_last),
            }
            if gt is not None:
                rec.update(compute_metrics(x, gt))
            history.append(rec)

        if state.n_updates_last == 0:
            break

    if track_history:
        return x, history
    return x


def create_unet_denoiser(model, device: str = "cpu", clip_range=(0.0, 1.0)):
    """Wrap a PyTorch 2D UNet into a NumPy denoiser callable for ``pnp_resesop``."""
    import torch

    model = model.to(device)
    model.eval()

    def _denoise(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        h, w = arr.shape
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h or pad_w:
            arr_in = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant")
        else:
            arr_in = arr
        t = torch.from_numpy(arr_in).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(t).squeeze().cpu().numpy()
        out = out[:h, :w]
        if clip_range is not None:
            out = np.clip(out, clip_range[0], clip_range[1])
        return out.astype(np.float64)

    return _denoise


def create_inn_posterior_mean_denoiser(
    reconstructor, device: str = "cpu", clip_range=(0.0, 1.0)
):
    """Wrap a ``cond-inn4nanoct`` CiNN/CiUNet reconstructor as a posterior-mean denoiser."""
    import torch

    reconstructor.model.to(device)
    reconstructor.model.eval()

    def _denoise(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        h, w = arr.shape
        target_h = max(h, 256) if h == 255 else h
        target_w = max(w, 256) if w == 255 else w
        arr_in = np.pad(arr, ((0, target_h - h), (0, target_w - w)), mode="constant")
        t = torch.from_numpy(arr_in).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            out, _ = reconstructor._reconstruct(t, return_torch=True, return_std=True)
            if getattr(reconstructor, "residual", False):
                out = t - out
        out_np = out.squeeze().cpu().numpy()[:h, :w]
        if clip_range is not None:
            out_np = np.clip(out_np, clip_range[0], clip_range[1])
        return out_np.astype(np.float64)

    return _denoise
