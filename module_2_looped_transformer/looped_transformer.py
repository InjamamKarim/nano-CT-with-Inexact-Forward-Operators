"""Weight-shared Looped Transformer implementing adaptive-depth fixed-point iteration."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.operators_2d import LinearOperator2D
from track_b_pnp_unrolled.unrolled_resesop import TorchSparseLinearOperator


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block with multi-head self-attention and GELU MLP."""

    def __init__(self, dim: int = 32, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.norm1(tokens)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens


class LoopedUpdate(nn.Module):
    """Weight-shared update operator: x_{t+1} = x_t - NN_theta(x_t, grad, residual).

    Tokenizes image-aligned channels ``(x, grad, residual_map)`` into non-overlapping
    patches, applies a Transformer block, and projects tokens back to a spatial update.
    """

    def __init__(
        self,
        dim: int = 32,
        patch_size: int = 4,
        num_heads: int = 4,
        num_blocks: int = 1,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim=dim, num_heads=num_heads) for _ in range(num_blocks)]
        )
        self.norm_out = nn.LayerNorm(dim)
        self.patch_unembed = nn.ConvTranspose2d(dim, 1, kernel_size=patch_size, stride=patch_size)
        # Zero-init output projection so loop starts cleanly from data-fidelity descent
        nn.init.zeros_(self.patch_unembed.weight)
        nn.init.zeros_(self.patch_unembed.bias)
        inv_sp_one = float(np.log(np.expm1(1.0)))
        self.grad_step = nn.Parameter(torch.tensor(inv_sp_one, dtype=torch.float32))
        self.update_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def _align_residual(self, residual: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        """Align a sinogram or image residual tensor to ``(B, 1, H, W)``."""
        if residual.ndim == 3:
            residual = residual.unsqueeze(1)
        if residual.shape[-2:] == target_hw:
            return residual
        # Smooth summary resize of sinogram residual energy into image grid
        return F.interpolate(residual, size=target_hw, mode="bilinear", align_corners=False)

    def tokenize(
        self, x: torch.Tensor, grad: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
        b, _, h, w = x.shape
        res_map = self._align_residual(residual, (h, w))
        inp = torch.cat([x, grad, res_map], dim=1)
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            inp = F.pad(inp, (0, pad_w, 0, pad_h), mode="replicate")
        feat = self.patch_embed(inp)  # (B, dim, Hp, Wp)
        hp, wp = feat.shape[-2:]
        tokens = feat.flatten(2).transpose(1, 2)  # (B, Hp*Wp, dim)
        return tokens, (hp, wp), (h, w)

    def untokenize(
        self, tokens: torch.Tensor, grid_hw: Tuple[int, int], orig_hw: Tuple[int, int]
    ) -> torch.Tensor:
        b, _, d = tokens.shape
        hp, wp = grid_hw
        feat = self.norm_out(tokens).transpose(1, 2).reshape(b, d, hp, wp)
        delta = self.patch_unembed(feat)
        return delta[..., : orig_hw[0], : orig_hw[1]]

    def forward(
        self, x: torch.Tensor, grad: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        tokens, grid_hw, orig_hw = self.tokenize(x, grad, residual)
        for blk in self.blocks:
            tokens = blk(tokens)
        delta = self.untokenize(tokens, grid_hw, orig_hw)
        # Proximal / fixed-point form: explicit Landweber step + Transformer correction
        return x - F.softplus(self.grad_step) * grad - self.update_scale * delta


class LoopedTransformerReconstructor(nn.Module):
    """Adaptive-depth looped Transformer solving ``A_nom x ~= y_delta`` via fixed-point iteration."""

    def __init__(
        self,
        operator,
        dim: int = 32,
        patch_size: int = 4,
        num_heads: int = 4,
        num_blocks: int = 1,
        enforce_nonneg: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(operator, LinearOperator2D):
            self.operator = TorchSparseLinearOperator(operator)
            grad_scale = self.operator.init_step
        else:
            self.operator = operator
            grad_scale = 1.0
        self.register_buffer("grad_scale", torch.tensor(float(grad_scale), dtype=torch.float32))
        self.update = LoopedUpdate(
            dim=dim, patch_size=patch_size, num_heads=num_heads, num_blocks=num_blocks
        )
        self.enforce_nonneg = enforce_nonneg

    def forward(
        self,
        y: torch.Tensor,
        x0: Optional[torch.Tensor] = None,
        n_iter: int = 6,
        stop_tol: Optional[float] = None,
        return_trajectory: bool = False,
    ):
        b = y.shape[0]
        if x0 is None:
            im_h, im_w = self.operator.im_shape
            x = torch.zeros((b, 1, im_h, im_w), device=y.device, dtype=y.dtype)
        else:
            x = x0

        traj: List[torch.Tensor] = []
        diffs: List[float] = []
        steps_used = 0
        for _ in range(n_iter):
            residual = self.operator(x) - y
            grad = self.operator.adjoint(residual) * self.grad_scale
            x_next = self.update(x, grad, residual)
            if self.enforce_nonneg:
                x_next = F.relu(x_next)
            rel_diff = float(
                (torch.norm(x_next - x) / (torch.norm(x) + 1e-8)).detach().item()
            )
            diffs.append(rel_diff)
            x = x_next
            traj.append(x)
            steps_used += 1
            if stop_tol is not None and not self.training and steps_used >= 2 and rel_diff < stop_tol:
                break

        if return_trajectory:
            return x, traj, diffs, steps_used
        return x


def weighted_trajectory_loss(
    trajectory: List[torch.Tensor],
    gt: torch.Tensor,
    weights: Optional[List[float]] = None,
) -> torch.Tensor:
    """Weighted MSE across iterations: sum_t w_t ||x_t - x_gt||^2."""
    t_len = len(trajectory)
    if weights is None:
        raw = np.linspace(0.5, 1.5, t_len)
        weights = (raw / np.sum(raw)).tolist()
    total = torch.zeros((), device=gt.device, dtype=gt.dtype)
    for w_t, x_t in zip(weights, trajectory):
        total = total + float(w_t) * F.mse_loss(x_t, gt)
    return total


def train_looped_transformer(
    model: LoopedTransformerReconstructor,
    y_train: torch.Tensor,
    gt_train: torch.Tensor,
    t_train: int = 4,
    epochs: int = 40,
    lr: float = 5e-3,
    seed: int = 0,
) -> List[float]:
    """Train the looped Transformer with weighted multi-step trajectory supervision."""
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses: List[float] = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        _, traj, _, _ = model(y_train, n_iter=t_train, return_trajectory=True)
        loss = weighted_trajectory_loss(traj, gt_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        losses.append(float(loss.item()))
    model.eval()
    return losses
