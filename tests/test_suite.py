"""Comprehensive unit and integration tests for local nano-CT extension modules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.operators_2d import build_parallel_2d_operator, make_synthetic_phantom_2d
from evaluation.compare_methods import build_comparison_table, dataframe_to_markdown
from evaluation.data_loader import get_split_slice, load_phantoms, load_recos
from evaluation.metrics import (
    compute_metrics,
    evaluate_method,
    fsc_curve,
    fsc_resolution,
    gaussian_nll,
    uncertainty_calibration,
    uncertainty_error_correlation,
)
from scripts.convert_dataset import check_dataset_presence
from track_a_3d.models_3d import SliceWise2DWrapper, UNet2D, UNet25D, UNet3D
from track_a_3d.operators_3d import (
    MotionModel3D,
    Parallel3DOperator,
    make_synthetic_phantom_3d,
)
from track_b_pnp_unrolled.pnp_resesop import create_unet_denoiser, pnp_resesop
from track_b_pnp_unrolled.resesop_core import resesop_kaczmarz, resesop_stripe_projection
from track_b_pnp_unrolled.unrolled_resesop import UnrolledRESESOPBlock, train_unrolled_resesop
from track_c_local_tomo.truncation import (
    build_local_operator,
    estimate_eta_trunc,
    make_detector_mask,
    make_roi_mask,
    run_local_tomo_resesop,
    truncate_sinogram,
)
from track_d_uq.uq_propagation import (
    combine_uncertainties,
    evaluate_uq,
    first_order_operator_variance,
    mc_operator_uncertainty,
    save_uncertainty_bundle,
)
from track_e_real_data.fine_tuning import fine_tune_postprocessor, freeze_encoder
from track_e_real_data.noref_metrics import (
    artifact_power_uniform,
    contrast_to_noise_ratio,
    forward_consistency_report,
    gradient_sharpness,
)
from track_e_real_data.preprocessing import (
    estimate_motion_from_fiducials,
    normalize_ct_intensity,
)


def test_metrics_and_roi_mask():
    gt = make_synthetic_phantom_2d(32, seed=0)
    assert np.isclose(compute_metrics(gt, gt)["SSIM"], 1.0)
    assert np.isinf(compute_metrics(gt, gt)["PSNR"])

    noisy = np.clip(gt + np.random.default_rng(0).normal(0, 0.05, gt.shape), 0, 1)
    # 256->255 style 1-pixel crop alignment check
    padded = np.pad(noisy, ((0, 1), (0, 1)), mode="constant")
    m = compute_metrics(padded, gt)
    assert 15.0 < m["PSNR"] < 40.0
    assert 0.3 < m["SSIM"] < 1.0

    roi = make_roi_mask(gt.shape, roi_radius_fraction=0.5)
    m_roi = compute_metrics(noisy, gt, mask=roi)
    assert np.isfinite(m_roi["PSNR"]) and 0.0 <= m_roi["SSIM"] <= 1.0

    summary = evaluate_method([noisy, noisy], [gt, gt], "test-method", runtimes=[0.1, 0.2])
    assert summary["method"] == "test-method"
    assert summary["n_samples"] == 2
    assert np.isclose(summary["runtime_mean_s"], 0.15)


def test_data_loader_and_splits(tmp_path: Path):
    s_test = get_split_slice("test", 32095)
    assert s_test.start == 31774 and s_test.stop == 32095
    assert s_test.stop - s_test.start == 321

    # Synthetic on-disk layout matching cond-inn4nanoct
    (tmp_path / "data" / "phantom").mkdir(parents=True)
    (tmp_path / "data" / "recos" / "perturbed" / "parallel-beam").mkdir(parents=True)
    ph = np.zeros((100, 16, 16), dtype=np.float32)
    ph[:] = 0.5
    np.save(tmp_path / "data" / "phantom" / "phantom.npy", ph)
    np.save(tmp_path / "data" / "recos" / "perturbed" / "parallel-beam" / "fbp.npy", ph + 0.1)

    loaded_ph = load_phantoms(tmp_path / "data", split="test")
    loaded_fbp = load_recos("FBP", split="test", data_dir=tmp_path / "data")
    assert loaded_ph.shape == (1, 16, 16)
    assert loaded_fbp.shape == (1, 16, 16)

    # Learned model output layout with std.npy
    pred_dir = (
        tmp_path / "trained-models" / "cinn" / "untrained-cond-net" / "residual"
        / "perturbed" / "parallel-beam" / "resesop" / "version_0" / "resesop" / "images_0"
    )
    pred_dir.mkdir(parents=True)
    np.save(pred_dir / "reco_nn.npy", np.ones((1, 16, 16), dtype=np.float32) * 0.5)
    np.save(pred_dir / "std.npy", np.ones((1, 16, 16), dtype=np.float32) * 0.05)
    recos, stds = load_recos(
        "CiNNRes",
        split="test",
        models_dir=tmp_path / "trained-models",
        return_std=True,
    )
    assert recos.shape == (1, 16, 16)
    assert stds.shape == (1, 16, 16)


def test_convert_dataset_missing_check(tmp_path: Path):
    assert not check_dataset_presence(tmp_path / "p", tmp_path / "f")


def test_2d_and_3d_operator_adjointness():
    rng = np.random.default_rng(7)
    op2 = build_parallel_2d_operator((16, 16), num_angles=12)
    x2 = rng.normal(size=op2.im_shape)
    y2 = rng.normal(size=op2.proj_shape)
    lhs2 = float(np.sum(op2.forward(x2) * y2))
    rhs2 = float(np.sum(x2 * op2.adjoint(y2)))
    assert np.isclose(lhs2, rhs2, rtol=1e-5, atol=1e-5)

    op3 = Parallel3DOperator((8, 12, 12), num_angles=10)
    x3 = rng.normal(size=op3.vol_shape)
    y3 = rng.normal(size=op3.range_shape)
    lhs3 = float(np.sum(op3.forward(x3) * y3))
    rhs3 = float(np.sum(x3 * op3.adjoint(y3)))
    assert np.isclose(lhs3, rhs3, rtol=1e-5, atol=1e-5)


def test_3d_motion_models_and_fsc():
    vol = make_synthetic_phantom_3d((16, 16, 16), seed=0)
    op3 = Parallel3DOperator((16, 16, 16), num_angles=8)
    traj = MotionModel3D(num_angles=8, max_shift_voxels=0.5, seed=0).sample()
    assert traj.rotations.shape == (8, 3, 3)
    assert traj.translations.shape == (8, 3)
    # Check SO(3) orthogonality
    assert np.allclose(traj.rotations[0] @ traj.rotations[0].T, np.eye(3), atol=1e-6)
    eta = op3.estimate_motion_eta(vol, traj)
    assert eta.shape == (8,) and np.all(eta >= 0.0)

    x_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    for model in (
        SliceWise2DWrapper(UNet2D(in_ch=1, base_ch=4)),
        UNet25D(context=1, base_ch=4),
        UNet3D(in_ch=1, base_ch=4),
    ):
        out = model(x_t)
        assert out.shape == x_t.shape

    freqs, fsc_self, hb = fsc_curve(vol, vol, n_shells=16, half_bit=True)
    valid = ~np.isnan(fsc_self)
    assert np.allclose(fsc_self[valid], 1.0, atol=1e-6)
    assert np.all((hb[valid] > 0.0) & (hb[valid] <= 1.0))
    assert fsc_resolution(freqs, fsc_self, hb) == pytest.approx(freqs[valid][-1])

    noisy = vol + np.random.default_rng(1).normal(0, 0.25, size=vol.shape)
    _, fsc_noisy, hb_noisy = fsc_curve(noisy, vol, n_shells=16, half_bit=True)
    assert fsc_resolution(freqs, fsc_noisy, hb_noisy) <= fsc_resolution(freqs, fsc_self, hb)


def test_resesop_pnp_and_unrolled():
    op = build_parallel_2d_operator((16, 16), num_angles=16)
    gt = make_synthetic_phantom_2d(16, seed=2)
    y = op.forward(gt)

    # Discrepancy residual decreases under RESESOP-Kaczmarz
    x0 = np.zeros_like(gt)
    x_one, state = resesop_stripe_projection(x0, op, y, eta=0.0, delta=0.001, two_directions=True)
    assert state.n_updates_last > 0
    assert np.linalg.norm(op.forward(x_one) - y) < np.linalg.norm(op.forward(x0) - y)

    x_res, hist = resesop_kaczmarz(op, y, eta=0.0, delta=0.001, n_iter=6, return_history=True)
    assert len(hist) >= 1
    assert np.linalg.norm(op.forward(x_res) - y) < 0.5 * np.linalg.norm(y)

    # PnP-RESESOP with both Gaussian denoiser and wrapped UNet
    x_pnp = pnp_resesop(
        op, y, eta=0.01, delta=0.001, rho=1.0,
        denoiser=lambda im: gaussian_filter(im, 0.5),
        n_iter=3, relaxation=0.5,
    )
    assert x_pnp.shape == gt.shape and np.all(x_pnp >= 0.0)

    unet_den = create_unet_denoiser(UNet2D(in_ch=1, base_ch=4))
    assert unet_den(x_pnp).shape == gt.shape

    # Unrolled RESESOP trains and reduces loss
    block = UnrolledRESESOPBlock(op, n_iter=4, use_learned_prior=True, prior_channels=4)
    y_t = torch.from_numpy(y).float().unsqueeze(0)
    gt_t = torch.from_numpy(gt).float().unsqueeze(0).unsqueeze(0)
    losses = train_unrolled_resesop(block, y_t, gt_t, epochs=12, lr=2e-2, seed=0)
    assert losses[-1] < losses[0]


def test_local_tomography_truncation():
    op_full = build_parallel_2d_operator((20, 20), num_angles=16)
    gt = make_synthetic_phantom_2d(20, seed=3)
    det_mask = make_detector_mask(op_full.proj_shape[1], roi_fraction=0.5)
    roi_mask = make_roi_mask((20, 20), roi_radius_fraction=0.5)
    y_full = op_full.forward(gt)
    y_trunc = truncate_sinogram(y_full, det_mask)
    assert np.all(y_trunc[:, ~det_mask] == 0.0)

    eta_trunc = estimate_eta_trunc(y_full, y_trunc, x_full=gt, roi_mask=roi_mask)
    assert eta_trunc >= 0.0
    op_local = build_local_operator(op_full, det_mask)
    reco = run_local_tomo_resesop(
        op_local, y_trunc, eta_motion=0.01, eta_trunc=eta_trunc / 100.0, n_iter=3
    )
    assert reco.shape == gt.shape
    m_roi = compute_metrics(reco, gt, mask=roi_mask)
    assert np.isfinite(m_roi["PSNR"])


def test_uq_propagation_and_calibration(tmp_path: Path):
    rng = np.random.default_rng(0)
    gt = np.zeros((64, 64), dtype=np.float64)
    sigma_true = 0.1
    reco = gt + rng.normal(0.0, sigma_true, size=gt.shape)
    sigma = np.full_like(gt, sigma_true)

    cal = uncertainty_calibration(reco, sigma, gt)
    assert 0.62 < cal["within_1sigma"] < 0.74
    assert 0.92 < cal["within_2sigma"] < 0.98
    assert cal["within_3sigma"] > 0.985

    nll = gaussian_nll(reco, sigma, gt)
    assert np.isfinite(nll)
    # Tight/miscalibrated sigma should yield much worse NLL
    assert gaussian_nll(reco, sigma * 0.1, gt) > nll

    # Positive correlation when sigma scales with true error magnitude
    err_scale = np.linspace(0.01, 0.2, gt.size).reshape(gt.shape)
    reco_het = gt + rng.normal(0.0, err_scale)
    corr = uncertainty_error_correlation(reco_het, err_scale, gt)
    assert corr["pearson_r"] > 0.4 and corr["spearman_rho"] > 0.4

    assert first_order_operator_variance(4.0, 0.1, 1.0, 0.01) == pytest.approx(4.0 * 0.11 ** 2)
    comb = combine_uncertainties(np.full((4, 4), 0.3), np.full((4, 4), 0.4))
    assert np.allclose(comb, 0.5)

    op = build_parallel_2d_operator((12, 12), num_angles=10)
    p = make_synthetic_phantom_2d(12, seed=0)
    y = op.forward(p)
    mean_r, std_r = mc_operator_uncertainty(lambda _e: op, y, eta=0.02, n_samples=3, n_iter=2)
    assert mean_r.shape == (12, 12) and std_r.shape == (12, 12)
    ev = evaluate_uq(mean_r, std_r + 0.01, p)
    assert "within_1sigma" in ev and "nll" in ev

    saved = save_uncertainty_bundle(tmp_path / "uq", mean_r, std_r, np.full_like(std_r, 0.02))
    assert (saved / "sigma_total.npy").exists()


def test_real_data_utils_and_comparison_table(tmp_path: Path):
    raw = np.array([[10.0, 20.0], [30.0, 50.0]], dtype=np.float32)
    norm, stats = normalize_ct_intensity(raw)
    assert np.isclose(norm.min(), 0.0) and np.isclose(norm.max(), 1.0)
    assert stats["vmin"] == 10.0 and stats["vmax"] == 50.0

    exp_pos = np.zeros((10, 3, 2))
    meas_pos = exp_pos + np.array([0.5, -0.25])
    mot = estimate_motion_from_fiducials(meas_pos, exp_pos)
    assert mot["max_shift"] == pytest.approx(np.hypot(0.5, 0.25))
    assert mot["residual_bound"] == pytest.approx(0.0)

    model = UNet2D(in_ch=1, base_ch=4)
    n_frozen = freeze_encoder(model)
    assert n_frozen > 0
    x = torch.rand(2, 1, 16, 16)
    y = torch.rand(2, 1, 16, 16)
    hist = fine_tune_postprocessor(model, [(x, y)], val_loader=[(x, y)], epochs=2, lr=1e-3, freeze_enc=True)
    assert len(hist["train_loss"]) == 2 and len(hist["val_loss"]) == 2

    img = np.zeros((16, 16))
    img[4:12, 4:12] = 0.8
    assert gradient_sharpness(img) > 0.0
    ap = artifact_power_uniform(img, img == 0.0)
    assert ap["uniform_variance"] == 0.0
    cnr = contrast_to_noise_ratio(img, img > 0.5, img < 0.1)
    assert cnr > 100.0

    op = build_parallel_2d_operator((16, 16), num_angles=10)
    y_meas = op.forward(img)
    rep = forward_consistency_report(img, op, y_meas, eta=0.01, delta=0.001)
    assert rep["global_consistent"] is True

    # Comparison table merges CSVs cleanly
    df = build_comparison_table([PROJECT_ROOT / "evaluation" / "nonexistent.csv"], include_template_rows=True)
    assert len(df) == 9
    md = dataframe_to_markdown(df)
    assert "RESESOP-Kaczmarz" in md and "Total-UQ pipeline (new)" in md
