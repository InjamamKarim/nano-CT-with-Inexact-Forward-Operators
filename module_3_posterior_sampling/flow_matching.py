"""Route 3B: Residual Endpoint Flow Matching conditioned on reconstruction, data, and eta_post."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from module_3_posterior_sampling.dps_marginalized import _sinusoidal_time_embedding


class ConditionalVelocityNet(nn.Module):
    """Conditional velocity field ``v_theta(t, x_t; x_reco, y_cond, eta_post)``."""

    def __init__(self, base_ch: int = 16, time_dim: int = 32, extra_cond_channels: int = 2) -> None:
        super().__init__()
        self.time_dim = time_dim
        # Channels: [x_t, x_reco, y_cond (e.g. adjoint backprojection), eta_post_map]
        in_ch = 2 + extra_cond_channels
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
        self.dec = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, kernel_size=3, padding=1),
            nn.GroupNorm(min(4, base_ch), base_ch),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(base_ch * 2, 1, kernel_size=3, padding=1)

    def forward(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
        x_reco: torch.Tensor,
        y_cond: Optional[torch.Tensor] = None,
        eta_post: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h, w = x_t.shape
        if t.ndim == 0:
            t = t.expand(b)
        if y_cond is None:
            y_map = torch.zeros_like(x_t)
        elif y_cond.shape[-2:] != (h, w):
            y_map = F.interpolate(
                y_cond.unsqueeze(1) if y_cond.ndim == 3 else y_cond,
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
        else:
            y_map = y_cond if y_cond.ndim == 4 else y_cond.unsqueeze(1)

        if eta_post is None:
            eta_map = torch.zeros_like(x_t)
        else:
            eta_t = eta_post.view(b, 1, 1, 1) if eta_post.ndim <= 1 else eta_post
            eta_map = eta_t.expand(b, 1, h, w).to(x_t.dtype)

        inp = torch.cat([x_t, x_reco, y_map, eta_map], dim=1)
        temb = self.time_mlp(_sinusoidal_time_embedding(t, self.time_dim))
        h1 = self.enc1(inp)
        h2 = self.enc2(F.avg_pool2d(h1, 2)) + temb[:, :, None, None]
        u = F.interpolate(h2, size=(h, w), mode="bilinear", align_corners=False)
        return self.head(torch.cat([self.dec(u), h1], dim=1))


def train_flow_matching(
    model: ConditionalVelocityNet,
    x_reco_train: torch.Tensor,
    x_gt_train: torch.Tensor,
    y_cond_train: Optional[torch.Tensor] = None,
    eta_post_train: Optional[torch.Tensor] = None,
    src_noise_std: float = 0.03,
    epochs: int = 80,
    lr: float = 3e-3,
    seed: int = 0,
) -> List[float]:
    """Train residual endpoint flow matching: x_t = (1 - t) * x_0 + t * x_gt."""
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n = x_reco_train.shape[0]
    device = x_reco_train.device
    losses: List[float] = []

    model.train()
    for _ in range(epochs):
        t = torch.rand(n, device=device)
        t_view = t.view(n, 1, 1, 1)
        # Optional stochastic endpoint perturbation yields multi-sample posterior spread
        x_0 = x_reco_train + src_noise_std * torch.randn_like(x_reco_train)
        x_t = (1.0 - t_view) * x_0 + t_view * x_gt_train
        target_v = x_gt_train - x_0
        pred_v = model(t, x_t, x_reco_train, y_cond=y_cond_train, eta_post=eta_post_train)
        loss = F.mse_loss(pred_v, target_v)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    return losses


def sample_flow_posterior(
    model: ConditionalVelocityNet,
    x_reco: torch.Tensor,
    y_cond: Optional[torch.Tensor] = None,
    eta_post: Optional[torch.Tensor] = None,
    num_steps: int = 8,
    num_samples: int = 16,
    src_noise_std: float = 0.03,
    method: str = "heun",
    seed: int = 0,
    clip_range: Tuple[float, float] = (0.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the learned velocity field from ``x_reco (+ noise)`` to posterior samples."""
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    if x_reco.ndim == 2:
        x_reco = x_reco.unsqueeze(0).unsqueeze(0)
    elif x_reco.ndim == 3:
        x_reco = x_reco.unsqueeze(1)
    x_r = x_reco.to(device).float().expand(num_samples, -1, -1, -1)

    yc = None
    if y_cond is not None:
        yc_t = y_cond.to(device).float()
        if yc_t.ndim == 2:
            yc_t = yc_t.unsqueeze(0).unsqueeze(0)
        elif yc_t.ndim == 3:
            yc_t = yc_t.unsqueeze(1)
        yc = yc_t.expand(num_samples, -1, -1, -1)

    ep = None
    if eta_post is not None:
        ep_t = eta_post.to(device).float() if isinstance(eta_post, torch.Tensor) else torch.tensor([float(eta_post)], device=device)
        ep = ep_t.expand(num_samples)

    x = x_r + src_noise_std * torch.randn_like(x_r)
    dt = 1.0 / max(num_steps, 1)
    model.eval()
    with torch.no_grad():
        for k in range(num_steps):
            t0 = torch.full((num_samples,), k * dt, device=device)
            v0 = model(t0, x, x_r, y_cond=yc, eta_post=ep)
            if method == "heun":
                t1 = torch.full((num_samples,), (k + 1) * dt, device=device)
                x_euler = x + dt * v0
                v1 = model(t1, x_euler, x_r, y_cond=yc, eta_post=ep)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0

    raw_samples = x.squeeze(1).cpu().numpy()
    std_map = raw_samples.std(axis=0)
    if clip_range is not None:
        samples = np.clip(raw_samples, clip_range[0], clip_range[1])
    else:
        samples = raw_samples
    return samples.mean(axis=0), std_map, samples
