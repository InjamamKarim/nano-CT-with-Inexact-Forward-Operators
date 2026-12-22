"""Unit and integration tests for Modules 1–4 and the integrated pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.compare_advanced import build_advanced_table, to_markdown
from module_1_operator_posterior.operator_data import (
    MotionOperatorFamily,
    compute_matrix_diff_norm,
    generate_operator_error_dataset,
)
from module_1_operator_posterior.operator_posterior import (
    ConditionalAffineCouplingFlow,
    DeepONetDeltaA,
    DeepONetEnsemble,
    evaluate_operator_posterior_calibration,
    posterior_eta_post,
    train_operator_posterior,
)
from module_2_looped_transformer.looped_transformer import (
    LoopedTransformerReconstructor,
    LoopedUpdate,
    train_looped_transformer,
)
from module_3_posterior_sampling.dps_marginalized import (
    TimeConditionedScoreNet,
    dps_sample,
    posterior_bias_diagnostic,
    train_diffusion_prior,
)
from module_3_posterior_sampling.flow_matching import (
    ConditionalVelocityNet,
    sample_flow_posterior,
    train_flow_matching,
)
from module_4_conformal.conformal import (
    MondrianConformalCalibrator,
    SplitConformalCalibrator,
    compare_conformal_vs_heuristic,
    finite_sample_quantile,
)


def test_module_1_flow_invertibility_and_eta_post():
    flow = ConditionalAffineCouplingFlow(latent_dim=4, y_dim=20, cond_dim=8, hidden_dim=16, n_layers=4)
    y = torch.randn(5, 20)
    z = torch.randn(5, 4)
    cond = flow.encode_condition(y)
    u = z
    for layer in flow.layers:
        u, _ = layer.forward(u, cond)
    z_rec = u
    for layer in reversed(flow.layers):
        z_rec = layer.inverse(z_rec, cond)
    assert torch.allclose(z, z_rec, atol=1e-5)

    # NLL training reduces loss
    losses = train_operator_posterior(flow, y, z, epochs=15, lr=5e-3, batch_size=5, seed=0)
    assert losses[-1] < losses[0]

    # DeepONet & ensemble
    dn = DeepONetDeltaA(latent_dim=4)
    assert dn(z).shape == (5,)
    coords = torch.linspace(0, 1, 7).unsqueeze(-1)
    ens = DeepONetEnsemble(n_members=3, latent_dim=4)
    mean, std, _ = ens.predict(z, coords)
    assert mean.shape == (5, 7) and std.shape == (5, 7)

    # Paired operator-error dataset & eta_hat_post inference
    family = MotionOperatorFamily(im_shape=(12, 12), num_angles=10, latent_dim=4, max_angle_err_rad=0.05)
    ds = generate_operator_error_dataset(family, n_samples=4, noise_std=0.01, seed=0)
    assert ds[0].delta_a_norm >= 0.0
    assert compute_matrix_diff_norm(ds[0].operator_true, family.nominal_operator, mode="spectral") >= 0.0

    y_dim = int(np.prod(ds[0].y_delta.shape))
    flow2 = ConditionalAffineCouplingFlow(latent_dim=4, y_dim=y_dim, cond_dim=8, hidden_dim=16, n_layers=2)
    inf = posterior_eta_post(flow2, ds[0].y_delta, family.nominal_operator, family.build_operator, num_samples=4)
    assert inf["eta_hat_post"] >= 0.0 and len(inf["A_samples"]) == 4

    cal = evaluate_operator_posterior_calibration(
        np.array([0.2, 0.5, 0.8]),
        np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]),
    )
    assert 0.0 <= cal["ks_pvalue"] <= 1.0


def test_module_2_looped_transformer_sharing_and_adaptive_depth():
    family = MotionOperatorFamily(im_shape=(16, 16), num_angles=12, latent_dim=4)
    ds = generate_operator_error_dataset(family, n_samples=3, noise_std=0.005, seed=0)
    y_t = torch.from_numpy(np.stack([s.y_delta for s in ds])).float()
    gt_t = torch.from_numpy(np.stack([s.phantom for s in ds])).float().unsqueeze(1)

    # Standalone LoopedUpdate API check
    upd = LoopedUpdate(dim=16, patch_size=4, num_heads=4)
    x = torch.zeros(2, 1, 16, 16)
    g = torch.randn(2, 1, 16, 16)
    r = torch.randn(2, 12, family.num_detectors)
    assert upd(x, g, r).shape == x.shape

    model = LoopedTransformerReconstructor(family.nominal_operator, dim=16, patch_size=4, num_heads=4)
    losses = train_looped_transformer(model, y_t, gt_t, t_train=3, epochs=12, lr=1e-2, seed=0)
    assert losses[-1] < losses[0]

    # Extrapolate to T_test > T_train and verify early stopping triggers with loose tolerance
    with torch.no_grad():
        x_out, traj, diffs, steps = model(y_t[:1], n_iter=6, stop_tol=1e6, return_trajectory=True)
    assert steps == 2 and len(traj) == 2 and x_out.shape == gt_t[:1].shape
    with torch.no_grad():
        _, traj_full, _, steps_full = model(y_t[:1], n_iter=6, stop_tol=None, return_trajectory=True)
    assert steps_full == 6 and len(traj_full) == 6


def test_module_3_dps_marginalization_and_flow_matching():
    family = MotionOperatorFamily(im_shape=(12, 12), num_angles=10, latent_dim=4, max_angle_err_rad=0.05)
    ds = generate_operator_error_dataset(family, n_samples=4, noise_std=0.01, seed=0)
    x_gt = torch.from_numpy(np.stack([s.phantom for s in ds])).float().unsqueeze(1)
    y0 = torch.from_numpy(ds[0].y_delta).float()

    score_net = TimeConditionedScoreNet(in_ch=1, base_ch=8, time_dim=16)
    d_losses = train_diffusion_prior(score_net, x_gt, num_timesteps=12, epochs=10, lr=5e-3, seed=0)
    assert len(d_losses) == 10 and np.isfinite(d_losses[-1])

    m_nom, s_nom, nom_samples = dps_sample(
        score_net, y0, [family.nominal_operator], num_samples=3, num_timesteps=6, seed=0
    )
    ops_k = [family.nominal_operator, ds[0].operator_true]
    m_mar, s_mar, mar_samples = dps_sample(
        score_net, y0, ops_k, num_samples=3, num_timesteps=6, seed=0
    )
    assert m_nom.shape == (12, 12) and m_mar.shape == (12, 12)
    diag = posterior_bias_diagnostic(nom_samples, mar_samples, ds[0].phantom)
    assert "spread_ratio" in diag and "marginalized_nll" in diag

    # Residual endpoint flow matching with stochastic source produces multi-sample spread
    x_reco = torch.zeros_like(x_gt)
    y_bp = torch.from_numpy(np.stack([family.nominal_operator.adjoint(s.y_delta) for s in ds])).float().unsqueeze(1)
    eta_t = torch.tensor([s.delta_a_norm for s in ds], dtype=torch.float32)
    fm = ConditionalVelocityNet(base_ch=8, time_dim=16)
    f_losses = train_flow_matching(
        fm, x_reco, x_gt, y_cond_train=y_bp, eta_post_train=eta_t,
        src_noise_std=0.05, epochs=15, lr=5e-3, seed=0,
    )
    assert f_losses[-1] < f_losses[0]
    mean_f, std_f, samples_f = sample_flow_posterior(
        fm, x_reco[0], y_cond=y_bp[0], eta_post=eta_t[0], num_steps=4, num_samples=6, src_noise_std=0.05, seed=0
    )
    assert mean_f.shape == (12, 12) and samples_f.shape == (6, 12, 12)
    assert float(np.mean(std_f)) > 0.0


def test_module_4_conformal_finite_sample_and_mondrian():
    # Exact finite-sample quantile index check
    scores = np.arange(1, 101, dtype=np.float64)
    # ceil(101 * 0.9) = ceil(90.9) = 91
    assert finite_sample_quantile(scores, alpha=0.1) == 91.0
    # When (n+1)*(1-alpha) > n, returns +inf
    assert np.isinf(finite_sample_quantile(np.array([1.0, 2.0]), alpha=0.1))

    rng = np.random.default_rng(42)
    n_cal, n_test, h, w = 200, 200, 8, 8
    etas = rng.uniform(0.02, 0.12, size=n_cal + n_test)
    sig_true = np.broadcast_to(etas[:, None, None], (n_cal + n_test, h, w))
    sig_heur = 0.5 * sig_true  # under-dispersed heuristic uncertainty
    gt = np.zeros((n_cal + n_test, h, w))
    xh = gt + rng.normal(0.0, sig_true)

    res = compare_conformal_vs_heuristic(
        xh[:n_cal], sig_heur[:n_cal], gt[:n_cal],
        xh[n_cal:], sig_heur[n_cal:], gt[n_cal:],
        alpha=0.1, heuristic_k=1.0,
    )
    # Heuristic ±1σ should severely under-cover; conformal should hit ~90%
    assert res["heuristic_coverage"] < 0.70
    assert 0.87 <= res["conformal"]["empirical_coverage"] <= 0.94

    # Global L2 conformal set
    l2 = SplitConformalCalibrator(alpha=0.1, mode="l2_global")
    l2.fit(xh[:n_cal], sig_heur[:n_cal], gt[:n_cal])
    l2_eval = l2.evaluate(xh[n_cal:], sig_heur[n_cal:], gt[n_cal:])
    assert 0.82 <= l2_eval["empirical_coverage"] <= 0.98

    # Mondrian conformal stratified by eta
    mon = MondrianConformalCalibrator(alpha=0.1, n_strata=3, mode="pixelwise_marginal")
    mon.fit(xh[:n_cal], sig_heur[:n_cal], gt[:n_cal], etas[:n_cal])
    mon_eval = mon.evaluate(xh[n_cal:], sig_heur[n_cal:], gt[n_cal:], etas[n_cal:])
    assert 0.87 <= mon_eval["overall_coverage"] <= 0.94
    for s_res in mon_eval["per_stratum"].values():
        assert 0.85 <= s_res["empirical_coverage"] <= 0.95

    # Section 6 table builder check
    df = build_advanced_table([PROJECT_ROOT / "evaluation" / "nonexistent.csv"])
    assert len(df) == 9
    md = to_markdown(df)
    assert "Operator-posterior RESESOP" in md and "Total UQ + conformal" in md
