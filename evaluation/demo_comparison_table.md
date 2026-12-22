| Method | Type | PSNR | SSIM | FSC (3D) | Uncertainty calibrated? | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- |
| FBP | Analytical | 19.25 ± 0.28 | 0.2433 ± 0.0363 | — | No | — |
| Dremel | Iterative + geometry | 23.05 ± 0.27 | 0.2938 ± 0.0405 | — | No | — |
| RESESOP-Kaczmarz | Iterative + regularization | 11.99 ± 0.00 | 0.5365 ± 0.0000 | — | No | 0.3127 |
| UNet post-proc | Sequential learned | 32.45 ± 0.30 | 0.5451 ± 0.0413 | — | No | — |
| CiNN / CiUNet | Sequential learned + UQ | 27.29 ± 0.31 | 0.3706 ± 0.0446 | — | Partial | — |
| PnP-RESESOP (new) | Integrated | 15.64 ± 0.00 | 0.6017 ± 0.0000 | — | Partial | 0.3089 |
| Unrolled RESESOP (new) | End-to-end learned | 24.40 ± 0.00 | 0.8594 ± 0.0000 | — | No | 0.0256 |
| RESESOP + truncation (new) | Local tomography | 23.86 ± 0.00 | 0.9715 ± 0.0000 | — | No | 0.0799 |
| Total-UQ pipeline (new) | RESESOP + iNN + MC | 32.83 ± 0.00 | 0.9879 ± 0.0000 | — | Yes | 0.4323 |
| CiNNRes | Custom | 30.09 ± 0.32 | 0.4530 ± 0.0433 | — | — | — |
| CiUNetRes | Custom | 31.20 ± 0.29 | 0.4933 ± 0.0452 | — | — | — |
| Noisy-3D-Input | Degraded baseline | 24.37 ± 0.00 | 0.8453 ± 0.0000 | 0.487 | — | 0.0000 |
| SliceWise-2D-UNet | 3D learned post-proc | 26.37 ± 0.00 | 0.8964 ± 0.0000 | 0.487 | — | 0.0126 |
| 2.5D-UNet | 3D learned post-proc | 26.05 ± 0.00 | 0.8896 ± 0.0000 | 0.487 | — | 0.0132 |
| 3D-UNet | 3D learned post-proc | 25.50 ± 0.00 | 0.8736 ± 0.0000 | 0.487 | — | 0.0093 |
| Sequential-RESESOP+Denoiser | Sequential learned | 18.61 ± 0.00 | 0.6211 ± 0.0000 | — | — | 0.3128 |
| FBP-truncated | Analytical (truncated) | 13.87 ± 0.00 | 0.7272 ± 0.0000 | — | — | 0.0024 |
| RESESOP-motion-only | Local tomo (motion bound only) | 29.00 ± 0.00 | 0.9884 ± 0.0000 | — | — | 0.1890 |
| RESESOP+truncation+PostProc | Local tomo + post-proc | 20.88 ± 0.00 | 0.9400 ± 0.0000 | — | — | 0.0800 |
| RESESOP-MC-op-only | UQ ablation | 32.83 ± 0.00 | 0.9879 ± 0.0000 | — | Partial | 0.4323 |
| iNN-UQ-only | UQ ablation | 32.83 ± 0.00 | 0.9879 ± 0.0000 | — | Partial | 0.4323 |
