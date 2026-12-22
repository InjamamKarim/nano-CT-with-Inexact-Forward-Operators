"""Conditional normalizing flow q_psi(z_A | y_delta, A_nom) and DeepONet DeltaA net."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kstest

from common.operators_2d import LinearOperator2D
from module_1_operator_posterior.operator_data import compute_matrix_diff_norm


class _CouplingLayer(nn.Module):
    """Exact invertible conditional affine coupling layer (RealNVP-style)."""

    def __init__(self, latent_dim: int, cond_dim: int, hidden_dim: int, mask: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mask", mask.float())
        self.net = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        # Initialize near identity for stable early likelihood training
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _params(self, z_masked: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        st = self.net(torch.cat([z_masked, cond], dim=-1))
        s, t = st.chunk(2, dim=-1)
        s = 2.0 * torch.tanh(s / 2.0)  # bounded log-scale for numerical stability
        inv_mask = 1.0 - self.mask
        return s * inv_mask, t * inv_mask

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward map ``z -> u`` with exact log-determinant Jacobian."""
        z_m = z * self.mask
        s, t = self._params(z_m, cond)
        u = z_m + (1.0 - self.mask) * (z * torch.exp(s) + t)
        log_det = s.sum(dim=-1)
        return u, log_det

    def inverse(self, u: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Exact inverse map ``u -> z``."""
        u_m = u * self.mask
        s, t = self._params(u_m, cond)
        z = u_m + (1.0 - self.mask) * ((u - t) * torch.exp(-s))
        return z


class ConditionalAffineCouplingFlow(nn.Module):
    """Conditional normalizing flow modeling ``q_psi(z_A | y_delta, A_nom)``."""

    def __init__(
        self,
        latent_dim: int = 4,
        y_dim: int = 128,
        cond_dim: int = 32,
        hidden_dim: int = 64,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.y_dim = y_dim
        self.encoder = nn.Sequential(
            nn.Linear(y_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, cond_dim),
            nn.SiLU(),
        )
        layers = []
        for i in range(n_layers):
            mask = torch.zeros(latent_dim)
            if i % 2 == 0:
                mask[: latent_dim // 2] = 1.0
            else:
                mask[latent_dim // 2 :] = 1.0
            if latent_dim == 1:
                mask[:] = 0.0
            layers.append(_CouplingLayer(latent_dim, cond_dim, hidden_dim, mask))
        self.layers = nn.ModuleList(layers)

    def encode_condition(self, y_delta: torch.Tensor) -> torch.Tensor:
        flat = y_delta.reshape(y_delta.shape[0], -1)
        if flat.shape[1] != self.y_dim:
            raise ValueError(f"Expected flattened y_delta dim {self.y_dim}, got {flat.shape[1]}.")
        return self.encoder(flat)

    def log_prob(self, z: torch.Tensor, y_delta: torch.Tensor) -> torch.Tensor:
        """Exact conditional log-density ``log q_psi(z | y_delta)``."""
        cond = self.encode_condition(y_delta)
        u = z
        log_det_total = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        for layer in self.layers:
            u, ld = layer.forward(u, cond)
            log_det_total = log_det_total + ld
        log_base = -0.5 * (u ** 2 + np.log(2.0 * np.pi)).sum(dim=-1)
        return log_base + log_det_total

    def sample(
        self,
        y_delta: torch.Tensor,
        num_samples: int = 16,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Draw ``num_samples`` latent vectors ``z_A ~ q_psi(. | y_delta)``.

        Returns shape ``(B, num_samples, latent_dim)``.
        """
        if y_delta.ndim == 2:
            y_delta = y_delta.unsqueeze(0)
        b = y_delta.shape[0]
        cond = self.encode_condition(y_delta)
        cond_rep = cond.unsqueeze(1).expand(b, num_samples, -1).reshape(b * num_samples, -1)
        gen = None
        if seed is not None:
            gen = torch.Generator(device=y_delta.device).manual_seed(seed)
        u = torch.randn(b * num_samples, self.latent_dim, device=y_delta.device, generator=gen)
        z = u
        for layer in reversed(self.layers):
            z = layer.inverse(z, cond_rep)
        return z.reshape(b, num_samples, self.latent_dim)


# Convenience alias matching guideline naming
OperatorPosteriorModel = ConditionalAffineCouplingFlow


class DeepONetDeltaA(nn.Module):
    """DeepONet-style deterministic surrogate mapping ``(z_A, query_coord) -> Delta A`` norm/field."""

    def __init__(self, latent_dim: int = 4, coord_dim: int = 1, basis_dim: int = 32, hidden_dim: int = 64) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, basis_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(coord_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, basis_dim),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, z_a: torch.Tensor, coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        b = self.branch(z_a)
        if coords is None:
            # Predict positive scalar operator-error norm surrogate ||Delta A(z_A)||
            return F.softplus(b.mean(dim=-1) + self.bias)
        t = self.trunk(coords)  # (Q, basis_dim)
        return (b @ t.t()) + self.bias


class DeepONetEnsemble(nn.Module):
    """Ensemble of ``DeepONetDeltaA`` models providing predictive mean and std over Delta A."""

    def __init__(self, n_members: int = 5, latent_dim: int = 4, coord_dim: int = 1, basis_dim: int = 32) -> None:
        super().__init__()
        self.members = nn.ModuleList(
            [DeepONetDeltaA(latent_dim=latent_dim, coord_dim=coord_dim, basis_dim=basis_dim) for _ in range(n_members)]
        )

    def predict(self, z_a: torch.Tensor, coords: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        preds = torch.stack([m(z_a, coords) for m in self.members], dim=0)
        return preds.mean(dim=0), preds.std(dim=0), preds


def train_operator_posterior(
    model: ConditionalAffineCouplingFlow,
    y_train: torch.Tensor,
    z_train: torch.Tensor,
    epochs: int = 120,
    lr: float = 3e-3,
    batch_size: int = 32,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> List[float]:
    """Train conditional normalizing flow by exact maximum likelihood (NLL)."""
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = y_train.shape[0]
    losses: List[float] = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=y_train.device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            nll = -model.log_prob(z_train[idx], y_train[idx]).mean()
            nll.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += float(nll.item())
            n_batches += 1
        losses.append(epoch_loss / max(n_batches, 1))
    model.eval()
    return losses


def compute_operator_norm_diff(
    op_a: LinearOperator2D | torch.Tensor,
    op_b: LinearOperator2D | torch.Tensor,
    mode: str = "fro",
) -> float:
    """Compute ``||A_a - A_b||`` for either ``LinearOperator2D`` or dense torch tensors."""
    if isinstance(op_a, LinearOperator2D) and isinstance(op_b, LinearOperator2D):
        return compute_matrix_diff_norm(op_a, op_b, mode=mode)
    diff = op_a - op_b
    if isinstance(diff, torch.Tensor):
        if mode == "fro":
            return float(torch.linalg.norm(diff).item())
        return float(torch.linalg.matrix_norm(diff, ord=2).item())
    return float(np.linalg.norm(diff))


def posterior_eta_post(
    operator_posterior: ConditionalAffineCouplingFlow,
    y_delta: np.ndarray | torch.Tensor,
    nominal_operator: LinearOperator2D,
    operator_builder: Callable[[np.ndarray], LinearOperator2D],
    num_samples: int = 16,
    norm_mode: str = "fro",
    seed: int = 0,
    scale_to_ray: Optional[float] = None,
) -> Dict[str, object]:
    """Infer ``eta_hat_post(y_delta) = sqrt(E_{z_A ~ q_psi}[||A(z_A) - A_nom||^2])``."""
    device = next(operator_posterior.parameters()).device
    y_t = (
        y_delta.to(device).float()
        if isinstance(y_delta, torch.Tensor)
        else torch.from_numpy(np.asarray(y_delta, dtype=np.float32)).to(device)
    )
    if y_t.ndim == 2:
        y_t = y_t.unsqueeze(0)

    operator_posterior.eval()
    with torch.no_grad():
        z_samples = operator_posterior.sample(y_t, num_samples=num_samples, seed=seed)[0].cpu().numpy()

    a_samples: List[LinearOperator2D] = []
    norm_sq_list: List[float] = []
    norms: List[float] = []
    for z_k in z_samples:
        op_k = operator_builder(z_k)
        a_samples.append(op_k)
        n_k = compute_matrix_diff_norm(op_k, nominal_operator, mode=norm_mode)
        norms.append(n_k)
        norm_sq_list.append(n_k * n_k)

    eta_post_raw = float(np.sqrt(np.mean(norm_sq_list)))
    if scale_to_ray is None:
        # Per-ray RMS scaling compatible with RESESOP stripe residual units
        eta_post_ray = eta_post_raw / float(np.sqrt(max(nominal_operator.matrix.shape[0], 1)))
    else:
        eta_post_ray = eta_post_raw * float(scale_to_ray)

    return {
        "eta_hat_post": eta_post_raw,
        "eta_hat_post_ray": eta_post_ray,
        "eta_samples": np.asarray(norms, dtype=np.float64),
        "z_samples": z_samples,
        "A_samples": a_samples,
    }


def evaluate_operator_posterior_calibration(
    true_norms: np.ndarray,
    posterior_norm_samples: np.ndarray,
) -> Dict[str, object]:
    """PIT / quantile uniformity test of true ``||Delta A_true||`` under posterior samples.

    Parameters
    ----------
    true_norms : np.ndarray, shape (N,)
    posterior_norm_samples : np.ndarray, shape (N, K)
    """
    t = np.asarray(true_norms, dtype=np.float64)
    s = np.asarray(posterior_norm_samples, dtype=np.float64)
    quantiles = np.mean(s <= t[:, None], axis=1)
    ks_res = kstest(quantiles, "uniform")
    return {
        "quantiles": quantiles,
        "mean_quantile": float(np.mean(quantiles)),
        "std_quantile": float(np.std(quantiles)),
        "ks_statistic": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
    }
