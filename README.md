# nano-CT with Inexact Forward Operators — Local Extensions

All custom code lives **outside** the three cloned upstream repositories (`cond-inn4nanoct/`, `resesop/`, `generate-data-4-nanoct/`), which remain untouched.

## Project Layout

```text
nano-CT-with-Inexact-Forward-Operators/
├── cond-inn4nanoct/                 # Untouched upstream reference repo
├── resesop/                         # Untouched upstream reference repo
├── generate-data-4-nanoct/          # Untouched upstream reference repo
├── configs/
│   └── default.yaml                 # Seeds, dataset splits, RESESOP/Dremel params
├── common/
│   └── operators_2d.py              # Exact-adjoint sparse 2D parallel-beam operator & FBP
├── scripts/
│   └── convert_dataset.py           # Local HDF5/PKL/NPY -> data/*.npy converter
├── evaluation/
│   ├── metrics.py                   # PSNR, SSIM (w/ ROI mask), 3D FSC (half-bit), UQ metrics
│   ├── data_loader.py               # Exact split loader matching PhantomDataset
│   ├── run_baseline.py              # Step 1 baseline evaluation -> baseline_results.csv
│   └── compare_methods.py           # Step 7 unified comparison table (CSV + Markdown)
├── track_a_3d/                      # Step 2: 3D operators (ODL + NumPy), motion, 2D/2.5D/3D U-Net
├── track_b_pnp_unrolled/            # Step 3: RESESOP-Kaczmarz, PnP-RESESOP, UnrolledRESESOPBlock
├── track_c_local_tomo/              # Step 4: Truncation, eta_trunc, ROI-only evaluation
├── track_d_uq/                      # Step 5: MC operator UQ, total UQ, calibration & NLL
├── track_e_real_data/               # Step 6: Normalization, fiducials, fine-tuning, no-ref metrics
├── tests/
│   └── test_suite.py                # Unit & integration tests for all local modules
├── parallel_beam_nano_ct_dataset/experiment#1/{results,results_dremel}/
├── fan_beam_nano_ct_dataset/experiment#1/{results,results_dremel}/
├── data/{phantom,recos}/
└── trained-models/{cinn,iunet,unet}/
```

## Quick Start

Use the `dnlp` conda environment (contains `numpy`, `scipy`, `scikit-image`, `pandas`, `torch`, `pytest`, `PyYAML`):

```bash
PY=/opt/homebrew/Caskroom/miniforge/base/envs/dnlp/bin/python
```

### 1. Prepare data (when Zenodo archives are downloaded)

Download the datasets and unpack them into `parallel_beam_nano_ct_dataset/experiment#1/` and `fan_beam_nano_ct_dataset/experiment#1/` (see `cond-inn4nanoct/README.md` for DOIs). Then run the local converter (no edits to `cond-inn4nanoct/`):

```bash
PYTHONDONTWRITEBYTECODE=1 $PY scripts/convert_dataset.py --spath_out data/
```

### 2. Run Baseline Evaluation & Track Benchmarks

```bash
# Real baseline (once data/ and trained-models/ are populated)
PYTHONDONTWRITEBYTECODE=1 $PY evaluation/run_baseline.py

# Smoke test of the evaluation harness without the 200GB dataset
PYTHONDONTWRITEBYTECODE=1 $PY evaluation/run_baseline.py --synthetic_demo

# Track proof-of-concept benchmarks
PYTHONDONTWRITEBYTECODE=1 $PY track_a_3d/evaluate_3d.py
PYTHONDONTWRITEBYTECODE=1 $PY track_b_pnp_unrolled/evaluate_track_b.py
PYTHONDONTWRITEBYTECODE=1 $PY track_c_local_tomo/evaluate_track_c.py
PYTHONDONTWRITEBYTECODE=1 $PY track_d_uq/evaluate_track_d.py

# Build Step 7 comparison table (CSV + Markdown)
PYTHONDONTWRITEBYTECODE=1 $PY evaluation/compare_methods.py

# Advanced Modules 1–4 & integrated pipeline
PYTHONDONTWRITEBYTECODE=1 $PY module_1_operator_posterior/evaluate_module_1.py
PYTHONDONTWRITEBYTECODE=1 $PY module_2_looped_transformer/evaluate_module_2.py
PYTHONDONTWRITEBYTECODE=1 $PY module_3_posterior_sampling/evaluate_module_3.py
PYTHONDONTWRITEBYTECODE=1 $PY module_4_conformal/evaluate_module_4.py
PYTHONDONTWRITEBYTECODE=1 $PY pipeline_integrated.py
PYTHONDONTWRITEBYTECODE=1 $PY evaluation/compare_advanced.py

# Run test suite (Tracks A–E + Modules 1–4)
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/Caskroom/miniforge/base/envs/dnlp/bin/pytest -q
```

## Advanced Statistical Inference Framework (Modules 1–4)

- `module_1_operator_posterior/` — conditional normalizing flow $q_\psi(z_A \mid y^\delta, A_\eta)$, DeepONet $\Delta A$ surrogate/ensemble, $\hat{\eta}_{\text{post}}(y^\delta)$, PIT calibration, and downstream RESESOP gain.
- `module_2_looped_transformer/` — weight-shared `LoopedUpdate` / `LoopedTransformerReconstructor` with multi-step trajectory loss, adaptive stopping, and extrapolation beyond training depth.
- `module_3_posterior_sampling/` — Route 3A operator-error-marginalized DPS (with nominal vs. marginalized bias diagnostic) and Route 3B conditional residual endpoint flow matching.
- `module_4_conformal/` — finite-sample split conformal (`l2_global`, `pixelwise_max`, `pixelwise_marginal`) and $\hat{\eta}_{\text{post}}$-stratified Mondrian conformal calibration.
- `pipeline_integrated.py` — end-to-end orchestration connecting Modules 1 → 2 → 3 → 4, summarized via `evaluation/compare_advanced.py`.

## Reproducibility Checklist (Step 8)

- [x] `evaluation/metrics.py` is centralized and used across all tracks.
- [x] Dataset splits match the paper (`train`: `[0, 30490)`, `val`: `[30490, 31774)`, `test`: `[31774, 32095)`).
- [x] Random seeds are fixed and recorded in `configs/default.yaml`.
- [x] RESESOP/Dremel hyperparameters match the paper (`tau=1.00001`, `delta=0.001`, `rho=1.0`, `N=20`, Dremel `N=32`).
- [x] 3D FSC implements the van Heel & Schatz half-bit threshold criterion.
- [x] Uncertainty maps are saved alongside reconstructions (`save_uncertainty_bundle`) and evaluated with calibration intervals, NLL, and error correlation.
