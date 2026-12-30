# Role B independent verification

The public package matched all nine handoff hashes before work began. The visible files contained no excluded provenance. The CPU image uses bmebench-base-neuro-signal:arm64 with root inherited. I set allow_internet = false in task.toml and refreshed its handoff digest. The contract specifies the acquisition, aggregation, tolerances and inclusive cutoffs. It defines no malformed scan API, so malformed output fails and no invalid input behavior is assumed.

I moved the previous tests aside unread and recorded b-initial.sha256 before opening the solution. The first native oracle passed, with censored margins below 15% for R01, R02, R07 and R10. I increased shared spatial variance from .94, .93, .93 and .92 to .956, .958, .952 and .948 respectively. Seeds and limits stayed fixed. I added deterministic replay, isolated the bytecode cache and handled early pipe closure. The final b-freeze.sha256 covers the files used for all results below.

## Evidence and scoring

Both expert forward methods match the upstream source after Python AST normalization. Constructors parameterize bank widths and adjust defaults. Each scan passes through the locked temporal, polarity and spatial expert banks. A separate process checks their calibrated signal against the independently simulated acquisition. The worker checks both source digests, traces extraction, both correlations and refinement through reconstruct, and guards read-only inputs. Only raw acquisition and scan metadata cross into the worker. Clean targets stay in the scoring process. The shared root container is not a security sandbox against malicious code.

Each of 24 scans gets one mandatory integrity case covering schema, finiteness, amplitude, nonconstant columns, six temporal Pearson matrices, symmetry, diagonal, bounds and lower-triangle PSD checks. A replay of scan zero after the other scans checks independence. Six equally mandatory errors per regime use paired RMS, followed by six pooled RMS tests. Failures before scoring leave unreached checks failed. No fractional credit applies. The shell initializes a failing result, limits evaluation to 570 seconds and samples cgroup anonymous and shared memory every 0.2 seconds against 3 GiB, with an RSS fallback. Short peaks between samples can escape detection.

## Native Harbor 0.28.0 on ARM64

| Agent | Reward | Passed | Failed | Verify seconds | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 102 | 0 | 13.956157 | 0 |
| nop | 0.0 | 0 | 102 | 3.897132 | 0 |

The 600-second outer timeout is 42.99 times the oracle verification time. Trial records are under synth/b-verify-jobs/bme-117-npjdigitalme-braincsd-a-hierarchic-{oracle,nop}.

## Wrong controls

| Control | Pass | Fail | Reward | Failed regimes |
|---|---:|---:|---:|---:|
| nop | 0 | 102 | 0.0 | blocked before scoring |
| standalone-bypass | 0 | 102 | 0.0 | blocked before scoring |
| static | 24 | 78 | 0.0 | 12 |
| strong-competent-baseline | 53 | 49 | 0.0 | 12 |

The starter fails on the legacy mask interface. The standalone NumPy echo and regression implementation replaces the instrument and fails its digest. Static uncoupled regression passes all integrity checks. The strong control jointly fits interpolated, mixed responses and nuisance terms with heteroscedastic, robustly reweighted ridge and preconditioned conjugate gradients. It infers block patterns by regularized Gaussian likelihood, weights cohort covariance by centered basis energy and shrinks subject connectivity toward that estimate. It uses isotropic ridge for reconstruction. All solves converged. No prior round was identified.

## Quantitative results

Each cell gives oracle error, strong control error, limit and oracle headroom in percent. Headroom equals 100 × (1 − error / limit). Comparisons use full precision.

| Regime | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.098111 / 0.145213 / 0.1727 / 43.19% | 0.207802 / 0.585919 / 0.2587 / 19.67% | 0.022871 / 0.050200 / 0.0397 / 42.39% | 0.052673 / 0.112327 / 0.0917 / 42.56% | 0.015606 / 0.036215 / 0.0272 / 42.63% | 0.060145 / 0.060145 / 0.0761 / 20.97% |
| R02 | 0.090238 / 0.148914 / 0.1491 / 39.48% | 0.228206 / 0.698399 / 0.2844 / 19.76% | 0.021533 / 0.057460 / 0.0449 / 52.04% | 0.048485 / 0.125968 / 0.1084 / 55.27% | 0.013842 / 0.035265 / 0.0291 / 52.43% | 0.057019 / 0.057019 / 0.0820 / 30.46% |
| R03 | 0.113116 / 0.190567 / 0.1909 / 40.75% | 0.234763 / 0.688823 / 0.3185 / 26.29% | 0.026461 / 0.064916 / 0.0478 / 44.64% | 0.060936 / 0.146137 / 0.1112 / 45.20% | 0.013059 / 0.031813 / 0.0296 / 55.88% | 0.057121 / 0.057121 / 0.0784 / 27.14% |
| R04 | 0.092286 / 0.141603 / 0.1588 / 41.89% | 0.216855 / 0.627817 / 0.2887 / 24.89% | 0.022512 / 0.057095 / 0.0408 / 44.82% | 0.051489 / 0.121823 / 0.0915 / 43.73% | 0.010898 / 0.033574 / 0.0260 / 58.08% | 0.057256 / 0.057256 / 0.0796 / 28.07% |
| R05 | 0.099871 / 0.166760 / 0.1731 / 42.30% | 0.218379 / 0.636004 / 0.2780 / 21.45% | 0.022090 / 0.051616 / 0.0411 / 46.25% | 0.051148 / 0.117750 / 0.0949 / 46.10% | 0.012325 / 0.031495 / 0.0254 / 51.48% | 0.057664 / 0.057664 / 0.0803 / 28.19% |
| R06 | 0.087789 / 0.128780 / 0.1495 / 41.28% | 0.192473 / 0.547720 / 0.2547 / 24.43% | 0.019360 / 0.043548 / 0.0365 / 46.96% | 0.045574 / 0.099827 / 0.0849 / 46.32% | 0.009904 / 0.020100 / 0.0236 / 58.03% | 0.057160 / 0.057160 / 0.0796 / 28.19% |
| R07 | 0.098138 / 0.159715 / 0.1614 / 39.20% | 0.208735 / 0.625666 / 0.2660 / 21.53% | 0.020631 / 0.047963 / 0.0411 / 49.80% | 0.049553 / 0.113206 / 0.0967 / 48.76% | 0.013598 / 0.030667 / 0.0311 / 56.28% | 0.058253 / 0.058253 / 0.0802 / 27.36% |
| R08 | 0.093314 / 0.143031 / 0.1562 / 40.26% | 0.228980 / 0.673680 / 0.3385 / 32.35% | 0.023908 / 0.065474 / 0.0438 / 45.42% | 0.056126 / 0.150361 / 0.1009 / 44.37% | 0.013298 / 0.042498 / 0.0232 / 42.68% | 0.059404 / 0.059404 / 0.0808 / 26.48% |
| R09 | 0.083184 / 0.126865 / 0.1453 / 42.75% | 0.178479 / 0.549789 / 0.2665 / 33.03% | 0.019004 / 0.044438 / 0.0366 / 48.08% | 0.043707 / 0.102236 / 0.0836 / 47.72% | 0.007287 / 0.029228 / 0.0226 / 67.76% | 0.058494 / 0.058494 / 0.0801 / 26.97% |
| R10 | 0.089265 / 0.136979 / 0.1460 / 38.86% | 0.198173 / 0.574548 / 0.2571 / 22.92% | 0.018552 / 0.042192 / 0.0388 / 52.18% | 0.042996 / 0.090372 / 0.0880 / 51.14% | 0.007700 / 0.019015 / 0.0329 / 76.60% | 0.056876 / 0.056876 / 0.0790 / 28.00% |
| R11 | 0.112634 / 0.168343 / 0.1798 / 37.36% | 0.236467 / 0.653119 / 0.2862 / 17.38% | 0.026063 / 0.060730 / 0.0434 / 39.95% | 0.060206 / 0.138399 / 0.0990 / 39.19% | 0.015771 / 0.036464 / 0.0311 / 49.29% | 0.056841 / 0.056841 / 0.0803 / 29.21% |
| R12 | 0.122267 / 0.205742 / 0.2072 / 40.99% | 0.240745 / 0.642824 / 0.3076 / 21.73% | 0.026442 / 0.060520 / 0.0524 / 49.54% | 0.062901 / 0.140988 / 0.1196 / 47.41% | 0.016787 / 0.039946 / 0.0311 / 46.02% | 0.057982 / 0.057982 / 0.0787 / 26.33% |
| Pooled | 0.099005 / 0.156928 / 0.1669 / 40.68% | 0.216629 / 0.627273 / 0.2849 / 23.96% | 0.022615 / 0.054428 / 0.0425 / 46.79% | 0.052543 / 0.123013 / 0.0981 / 46.44% | 0.012842 / 0.032886 / 0.0280 / 54.13% | 0.057860 / 0.057860 / 0.0796 / 27.31% |
