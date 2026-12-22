"""End-to-end differentiable unrolled RESESOP-Kaczmarz block."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.operators_2d import LinearOperator2D


def soft_threshold(x: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Elementwise soft-thresholding operator (differentiable almost everywhere)."""
    thr = F.softplus(threshold)
    return torch.sign(x) * F.relu(torch.abs(x) - thr)


class TorchSparseLinearOperator(nn.Module):
    """Differentiable forward/adjoint wrapper around a SciPy CSR matrix."""

    def __init__(self, operator: LinearOperator2D) -> None:
        super().__init__()
        self.im_shape = operator.im_shape
        self.proj_shape = operator.proj_shape
        coo = operator.matrix.tocoo()
        indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
        values = torch.tensor(coo.data, dtype=torch.float32)
        a = torch.sparse_coo_tensor(indices, values, size=coo.shape).coalesce()
        self.register_buffer("A", a)
        self.register_buffer("AT", a.t().coalesce())
        norm_sq = max(operator.estimate_norm_sq(), 1e-6)
        self.init_step = float(1.0 / norm_sq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x_flat = x.reshape(b, -1).t()  # (N_pix, B)
        y_flat = torch.sparse.mm(self.A, x_flat).t()  # (B, N_proj)
        return y_flat.reshape(b, *self.proj_shape)

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        b = y.shape[0]
        y_flat = y.reshape(b, -1).t()
        x_flat = torch.sparse.mm(self.AT, y_flat).t()
        return x_flat.reshape(b, 1, *self.im_shape)


class UnrolledRESESOPBlock(nn.Module):
    """Unrolled RESESOP-like iterative network with trainable step sizes and stripe widths.

    Accepts either a custom PyTorch operator providing ``forward(x)`` and ``adjoint(y)``
    or a ``LinearOperator2D`` instance (automatically wrapped into a sparse PyTorch module).
    """

    def __init__(
        self,
        operator,
        n_iter: int = 10,
        use_learned_prior: bool = True,
        prior_channels: int = 16,
    ) -> None:
        super().__init__()
        if isinstance(operator, LinearOperator2D):
            self.operator = TorchSparseLinearOperator(operator)
            init_step = self.operator.init_step
        else:
            self.operator = operator
            init_step = 1.0

        self.n_iter = n_iter
        self.register_buffer(
            "base_step", torch.tensor(float(init_step), dtype=torch.float32)
        )
        # Parameterize dimensionless multipliers in inverse-softplus space so
        # effective step size starts at base_step (~1 / ||A||^2) and stays positive.
        inv_sp_one = float(np.log(np.expm1(1.0)))
        self.step_sizes = nn.ParameterList(
            [nn.Parameter(torch.tensor(inv_sp_one, dtype=torch.float32)) for _ in range(n_iter)]
        )
        # Parameterized in inverse-softplus space around ~0.01
        self.stripe_widths = nn.ParameterList(
            [nn.Parameter(torch.tensor(-4.6, dtype=torch.float32)) for _ in range(n_iter)]
        )
        self.use_learned_prior = use_learned_prior
        if use_learned_prior:
            self.priors = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(1, prior_channels, kernel_size=3, padding=1),
                        nn.SiLU(inplace=True),
                        nn.Conv2d(prior_channels, 1, kernel_size=3, padding=1),
                    )
                    for _ in range(n_iter)
                ]
            )
        else:
            self.priors = nn.ModuleList()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        for t in range(self.n_iter):
            # Stripe-aware data-fidelity residual (soft-thresholding approximates stripe dead-zone)
            residual = self.operator(x) - y
            stripe_res = soft_threshold(residual, self.stripe_widths[t])
            grad = self.operator.adjoint(stripe_res)
            step = F.softplus(self.step_sizes[t]) * self.base_step
            x = x - step * grad
            if self.use_learned_prior:
                x = x + self.priors[t](x)
            x = F.relu(x)
        return x


def train_unrolled_resesop(
    model: UnrolledRESESOPBlock,
    y_train: torch.Tensor,
    gt_train: torch.Tensor,
    epochs: int = 30,
    lr: float = 1e-2,
    seed: int = 0,
    x0: Optional[torch.Tensor] = None,
) -> list[float]:
    """Train an ``UnrolledRESESOPBlock`` end-to-end with MSE loss."""
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []
    init = (
        torch.zeros_like(gt_train) if x0 is None else x0
    )
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(init, y_train)
        loss = F.mse_loss(pred, gt_train)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    model.eval()
    return losses
