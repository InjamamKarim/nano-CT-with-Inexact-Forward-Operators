| Method | Type | PSNR ↑ | SSIM ↑ | NLL ↓ | 1σ coverage | 2σ coverage | Interval width ↓ | Runtime (s) | Params |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FBP | Analytical | 19.25 ± 0.28 | 0.2433 ± 0.0363 | — | — | — | — | — | — |
| Dremel | Iterative + geometry | 23.05 ± 0.27 | 0.2938 ± 0.0405 | — | — | — | — | — | — |
| RESESOP-Kaczmarz | Iterative + regularization | 25.27 ± 0.27 | 0.3296 ± 0.0436 | — | — | — | — | — | — |
| UNet post-proc | Sequential learned | 32.45 ± 0.30 | 0.5451 ± 0.0413 | — | — | — | — | — | — |
| CiNN / CiUNet | Learned + heuristic UQ | 27.29 ± 0.31 | 0.3706 ± 0.0446 | — | — | — | — | — | — |
| Operator-posterior RESESOP | New, Module 1 | 21.83 ± 0.80 | 0.8940 ± 0.0182 | — | — | — | — | 0.0077 | 35,432 |
| Looped Transformer | New, Module 2 | 18.56 ± 2.30 | 0.8440 ± 0.0665 | — | — | — | — | 0.0063 | 3,299 |
| Flow-matching posterior | New, Module 3 | 28.29 ± 2.00 | 0.9785 ± 0.0095 | -1.713 | 80.3% | 92.1% | 0.0756 | 0.0292 | 3,377 |
| Total UQ + conformal | New, Modules 1–4 | 21.20 ± 0.85 | 0.8975 ± 0.0229 | 0.790 | 68.9% | 79.8% | 0.2864 | 0.0724 | 26,980 |
