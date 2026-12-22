"""Route 3A: Operator-error-marginalized Diffusion Posterior Sampling (DPS)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.operators_2d import LinearOperator2D
from evaluation.metrics import gaussian_nll, uncertainty_calibration
from track_b_pnp_unrolled.unrolled_resesop import TorchSparseLinearOperator


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    """Standard sinusoidal positional embedding for diffusion/flow step ``t``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class TimeConditionedScoreNet(nn.Module):
    """Lightweight time-conditioned 2D epsilon-prediction network for DDPM / DPS."""

    def __init__(self, in_ch: int = 1, base_ch: int = 16, time_dim: int = 32) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, base_ch * 2),
            nn.SiLU(),
            nn.Linear(base_ch * 2, base_ch * 2),
        )
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1),
            nn.GroupNorm(min(4, base_ch), base_ch),
            nn.SiLU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, padding=1),
            nn.GroupNorm(min(4, base_ch * 2), base_ch * 2),
            nn.SiLU(),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, kernel_size=3, padding=1),
            nn.GroupNorm(min(4, base_ch), base_ch),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(base_ch * 2, in_ch, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(x_t.shape[0])
        temb = self.time_mlp(_sinusoidal_time_embedding(t, self.time_dim))
        h1 = self.enc1(x_t)
        h2 = self.enc2(F.avg_pool2d(h1, 2))
        h2 = h2 + temb[:, :, None, None]
        u = F.interpolate(h2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec2(u)
        return self.head(torch.cat([d, h1], dim=1))


def make_ddpm_schedule(
    num_timesteps: int = 50,
    beta_start: float = 1e-4,
    beta_end: float = 0.04,
) -> Dict[str, torch.Tensor]:
    """Create linear beta schedule and cumulative alpha products."""
    betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars,
        "sqrt_alpha_bars": torch.sqrt(alpha_bars),
        "sqrt_one_minus_alpha_bars": torch.sqrt(1.0 - alpha_bars),
    }


def train_diffusion_prior(
    score_net: TimeConditionedScoreNet,
    x_train: torch.Tensor,
    num_timesteps: int = 50,
    epochs: int = 60,
    lr: float = 3e-3,
    seed: int = 0,
) -> List[float]:
    """Train epsilon-prediction diffusion prior with MSE denoising objective."""
    torch.manual_seed(seed)
    sched = make_ddpm_schedule(num_timesteps=num_timesteps)
    device = x_train.device
    sqrt_ab = sched["sqrt_alpha_bars"].to(device)
    sqrt_1mab = sched["sqrt_one_minus_alpha_bars"].to(device)

    optimizer = torch.optim.Adam(score_net.parameters(), lr=lr)
    losses: List[float] = []
    score_net.train()
    n = x_train.shape[0]
    for _ in range(epochs):
        t_idx = torch.randint(0, num_timesteps, (n,), device=device)
        eps = torch.randn_like(x_train)
        a = sqrt_ab[t_idx][:, None, None, None]
        b = sqrt_1mab[t_idx][:, None, None, None]
        x_t = a * x_train + b * eps
        pred_eps = score_net(x_t, t_idx.float() / max(num_timesteps - 1, 1))
        loss = F.mse_loss(pred_eps, eps)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    score_net.eval()
    return losses


def dps_sample(
    score_net: TimeConditionedScoreNet,
    y_delta: torch.Tensor,
    operators: Sequence[LinearOperator2D | TorchSparseLinearOperator],
    num_samples: int = 8,
    num_timesteps: int = 40,
    likelihood_scale: float = 0.5,
    noise_sigma: float = 0.01,
    seed: int = 0,
    clip_range: Tuple[float, float] = (0.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample from diffusion posterior with optional Monte Carlo operator marginalization.

    Pass ``operators=[nominal_op]`` for standard (potentially biased) DPS, or
    ``operators=A_samples`` (length ``K``) drawn from Module 1's ``q_psi(z_A | y_delta)``
    to average the likelihood score:
        grad_{x_t} log p_t(y | x_t) ~= (1/K) sum_k grad_{x_t} log p_t(y | x_t, A_k).
    """
    if not operators:
        raise ValueError("At least one operator must be supplied to dps_sample.")
    torch.manual_seed(seed)
    device = next(score_net.parameters()).device
    torch_ops = [
        op if isinstance(op, TorchSparseLinearOperator) else TorchSparseLinearOperator(op).to(device)
        for op in operators
    ]
    im_h, im_w = torch_ops[0].im_shape
    if y_delta.ndim == 2:
        y_delta = y_delta.unsqueeze(0)
    y_rep = y_delta.to(device).float().expand(num_samples, -1, -1)

    sched = make_ddpm_schedule(num_timesteps=num_timesteps)
    betas = sched["betas"].to(device)
    alphas = sched["alphas"].to(device)
    alpha_bars = sched["alpha_bars"].to(device)

    x_t = torch.randn((num_samples, 1, im_h, im_w), device=device)
    score_net.eval()
    inv_k = 1.0 / len(torch_ops)
    denom_var = max(noise_sigma ** 2, 1e-6)

    for step in reversed(range(num_timesteps)):
        t_norm = torch.full((num_samples,), step / max(num_timesteps - 1, 1), device=device)
        x_in = x_t.detach().requires_grad_(True)
        eps_pred = score_net(x_in, t_norm)

        ab = alpha_bars[step]
        sqrt_ab = torch.sqrt(ab)
        sqrt_1mab = torch.sqrt(1.0 - ab)
        # Tweedie denoised estimate x_0_hat
        x0_hat = (x_in - sqrt_1mab * eps_pred) / torch.clamp(sqrt_ab, min=1e-4)

        # Average negative log-likelihood across sampled operators A(z_A^(k))
        nll_sum = torch.zeros((), device=device)
        for op_k in torch_ops:
            res = op_k(x0_hat) - y_rep
            nll_sum = nll_sum + 0.5 * torch.sum(res ** 2) / denom_var
        avg_nll = nll_sum * inv_k
        grad_x = torch.autograd.grad(avg_nll, x_in)[0]

        with torch.no_grad():
            alpha = alphas[step]
            beta = betas[step]
            mean = (x_t - (beta / torch.clamp(sqrt_1mab, min=1e-4)) * eps_pred) / torch.sqrt(alpha)
            if step > 0:
                noise = torch.randn_like(x_t)
                x_prev = mean + torch.sqrt(beta) * noise
            else:
                x_prev = mean
            # Normalize likelihood step for numerical stability across scales
            grad_norm = torch.norm(grad_x.flatten(1), dim=1, keepdim=True).view(-1, 1, 1, 1)
            step_grad = grad_x / torch.clamp(grad_norm, min=1.0)
            x_t = x_prev - likelihood_scale * step_grad

    samples = x_t.detach().squeeze(1).cpu().numpy()
    if clip_range is not None:
        samples = np.clip(samples, clip_range[0], clip_range[1])
    return samples.mean(axis=0), samples.std(axis=0), samples


def posterior_bias_diagnostic(
    samples_nominal: np.ndarray,
    samples_marginalized: np.ndarray,
    gt: np.ndarray,
) -> Dict[str, float]:
    """Compare biased nominal-A_nom DPS against operator-marginalized DPS."""
    m_nom, s_nom = samples_nominal.mean(axis=0), samples_nominal.std(axis=0)
    m_mar, s_mar = samples_marginalized.mean(axis=0), samples_marginalized.std(axis=0)
    cal_nom = uncertainty_calibration(m_nom, s_nom, gt)
    cal_mar = uncertainty_calibration(m_mar, s_mar, gt)
    nll_nom = gaussian_nll(m_nom, s_nom, gt)
    nll_mar = gaussian_nll(m_mar, s_mar, gt)
    return {
        "nominal_bias_l2": float(np.linalg.norm(m_nom - gt)),
        "marginalized_bias_l2": float(np.linalg.norm(m_mar - gt)),
        "mean_shift_l2": float(np.linalg.norm(m_mar - m_nom)),
        "nominal_mean_std": float(np.mean(s_nom)),
        "marginalized_mean_std": float(np.mean(s_mar)),
        "spread_ratio": float(np.mean(s_mar) / (np.mean(s_nom) + 1e-8)),
        "nominal_1sigma": cal_nom["within_1sigma"],
        "marginalized_1sigma": cal_mar["within_1sigma"],
        "nominal_2sigma": cal_nom["within_2sigma"],
        "marginalized_2sigma": cal_mar["within_2sigma"],
        "nominal_nll": nll_nom,
        "marginalized_nll": nll_mar,
    }
