"""Standalone RESESOP-Kaczmarz stripe projection matching Blanke et al. (2020)
and the paper's hyperparameters (tau=1.00001, delta=0.001, rho=1.0, N=20).

Implemented locally without modifying ``resesop/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from common.operators_2d import LinearOperator2D


def _broadcast_param(param: float | np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(param, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(shape, float(arr), dtype=np.float64)
    if arr.shape == shape:
        return arr
    if arr.ndim == 1 and len(shape) == 2 and arr.shape[0] == shape[0]:
        return np.broadcast_to(arr[:, None], shape).copy()
    if arr.ndim == 1 and len(shape) == 2 and arr.shape[0] == shape[1]:
        return np.broadcast_to(arr[None, :], shape).copy()
    return np.broadcast_to(arr, shape).copy()


def _project_two_directions(
    f_tilde: np.ndarray,
    u_new: np.ndarray,
    u_old: np.ndarray,
    norm_un_sq: float,
    norm_uo_sq: float,
    alpha_old: float,
    xi_old: float,
    eps: float = 1e-18,
) -> np.ndarray:
    """Project ``f_tilde`` onto the intersection of the current and previous stripes."""
    inner_uo_f = float(np.dot(u_old, f_tilde))
    if inner_uo_f > alpha_old + xi_old:
        diff = inner_uo_f - (alpha_old + xi_old)
    elif inner_uo_f < alpha_old - xi_old:
        diff = inner_uo_f - (alpha_old - xi_old)
    else:
        return f_tilde

    inner_un_uo = float(np.dot(u_new, u_old))
    denom = norm_un_sq * norm_uo_sq - inner_un_uo * inner_un_uo
    if denom <= eps:
        return f_tilde

    t = diff / denom
    t1 = -inner_un_uo * t
    t2 = norm_un_sq * t
    return f_tilde - t1 * u_new - t2 * u_old


@dataclass
class ResesopState:
    """State preserved across consecutive RESESOP-Kaczmarz sweeps."""

    u_old: Optional[np.ndarray] = None
    norm_uo_sq: float = 0.0
    alpha_old: float = 0.0
    xi_old: float = 0.0
    stopped: Optional[np.ndarray] = None
    n_updates_last: int = 0


def resesop_stripe_projection(
    x: np.ndarray,
    operator: LinearOperator2D,
    y: np.ndarray,
    eta: float | np.ndarray,
    delta: float | np.ndarray = 0.001,
    rho: float = 1.0,
    tau: float = 1.00001,
    two_directions: bool = True,
    non_negative: bool = True,
    state: Optional[ResesopState] = None,
) -> Tuple[np.ndarray, ResesopState]:
    """Perform one full Kaczmarz sweep of RESESOP stripe projections."""
    mat = operator.matrix
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data
    row_norm_sq = operator._row_norm_sq

    y_arr = np.asarray(y, dtype=np.float64).reshape(operator.proj_shape)
    eta_arr = _broadcast_param(eta, operator.proj_shape).ravel()
    delta_arr = _broadcast_param(delta, operator.proj_shape).ravel()
    y_flat = y_arr.ravel()
    eps_arr = delta_arr + eta_arr * float(rho)

    f = np.asarray(x, dtype=np.float64).ravel().copy()
    if state is None:
        state = ResesopState(stopped=np.zeros(y_flat.shape, dtype=bool))
    if state.stopped is None or state.stopped.shape != y_flat.shape:
        state.stopped = np.zeros(y_flat.shape, dtype=bool)
    else:
        state.stopped[:] = False

    n_updates = 0
    n_rows = mat.shape[0]
    for row_idx in range(n_rows):
        rn_sq = row_norm_sq[row_idx]
        if rn_sq <= 1e-18:
            state.stopped[row_idx] = True
            continue
        start, end = indptr[row_idx], indptr[row_idx + 1]
        cols = indices[start:end]
        vals = data[start:end].astype(np.float64, copy=False)

        res = float(np.dot(vals, f[cols])) - y_flat[row_idx]
        stripe_half = eps_arr[row_idx]
        if abs(res) <= tau * stripe_half:
            state.stopped[row_idx] = True
            continue

        # 1-direction projection onto stripe {z : |<a_i, z> - y_i| <= stripe_half}
        sign_r = 1.0 if res > 0.0 else -1.0
        step = sign_r * (abs(res) - stripe_half) / rn_sq
        f[cols] -= step * vals
        n_updates += 1

        if two_directions:
            u_new = np.zeros_like(f)
            u_new[cols] = vals * res
            norm_un_sq = (res * res) * rn_sq
            alpha_new = res * y_flat[row_idx]
            xi_new = stripe_half * abs(res)

            if state.u_old is not None and state.norm_uo_sq > 1e-18:
                f_cand = _project_two_directions(
                    f,
                    u_new=u_new,
                    u_old=state.u_old,
                    norm_un_sq=norm_un_sq,
                    norm_uo_sq=state.norm_uo_sq,
                    alpha_old=state.alpha_old,
                    xi_old=state.xi_old,
                )
                if np.all(np.isfinite(f_cand)):
                    f = f_cand

            state.u_old = u_new
            state.norm_uo_sq = norm_un_sq
            state.alpha_old = alpha_new
            state.xi_old = xi_new

        if non_negative:
            np.maximum(f, 0.0, out=f)

    state.n_updates_last = n_updates
    return f.reshape(operator.domain_shape), state


def resesop_kaczmarz(
    operator: LinearOperator2D,
    y: np.ndarray,
    eta: float | np.ndarray,
    delta: float | np.ndarray = 0.001,
    rho: float = 1.0,
    tau: float = 1.00001,
    n_iter: int = 20,
    two_directions: bool = True,
    non_negative: bool = True,
    x0: Optional[np.ndarray] = None,
    return_history: bool = False,
    history_fn: Optional[Callable[[np.ndarray, int], Dict[str, float]]] = None,
):
    """Run multi-iteration RESESOP-Kaczmarz reconstruction."""
    x = (
        np.zeros(operator.domain_shape, dtype=np.float64)
        if x0 is None
        else np.asarray(x0, dtype=np.float64).copy()
    )
    state = ResesopState()
    history: List[Dict[str, float]] = []

    for it in range(n_iter):
        x, state = resesop_stripe_projection(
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
        if return_history:
            rec: Dict[str, float] = {
                "iter": float(it + 1),
                "n_updates": float(state.n_updates_last),
            }
            if history_fn is not None:
                rec.update(history_fn(x, it + 1))
            history.append(rec)
        if state.n_updates_last == 0:
            break

    if return_history:
        return x, history
    return x
