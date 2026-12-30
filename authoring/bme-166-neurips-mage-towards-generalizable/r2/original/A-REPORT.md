# Role A verification | Round 1

Task `bme-166-neurips-mage-towards-generalizable` remains a single T07_NRE neuro-signal task for Linux arm64. The archived release and prior Role B and C reports describe Round 0. This handoff follows a new direct Docker gate. It makes no claim about a new blind solver trial.

## Why the earlier solution fails

The archived solver recovered each lead inside a Fourier subspace, enforced its energy, scored possible packet faults and retried difficult fits with other leads as guides. Its model assumes a stationary centered filter and independent epochs. In this release skew and contact loading alter the transfer function at each electrode and second. A common-average-referenced 4–16 Hz template derived from earlier complete scalp recordings is subtracted before nonlinear feature formation. Even exact handling of packet faults leaves a mismatched forward model under those assumptions.

The trial had no saved submission tree. I replayed the successful source edits from its session log into a clean copy of the archived starter. The replay passed 16/16 original checks with reward 1.0. All 60 regime metrics and all five pooled metrics match the archived receipt exactly. See `r1/original-r0.json`, `r1/replay-r0.json` and `a-controls/r0_winner/`. The new gate copies those same two files without an adapter, verifies their digests against the run log and scores the original API. The winner produced 48 scored outputs and failed all 25 quality comparisons. Its Round 1 reward was 0.0.

## Instrument and acquisition

The original exported neural backbone, loader, 449-array manifest and frozen weights are byte-identical to the archive. The upstream revision was rechecked against the local source in PROVENANCE.md. The transmitter executes all three convolutional and spectral patch branches. The scorer executes the full six-layer attention encoder and signal-dependent scale weighting network on the unsmoothed original grid. The synthetic radio and cap mechanisms are engineering extensions. No patient data or clinical performance claims are involved.

Four independent 48-second streams each contain 12 successive epochs. The 12 phantom workloads cover focal spikes, generalized discharges, boundary bursts, chirps, sleep spindles, motor modulation, high-frequency bursts, slow waves, burst suppression, slowing, ocular transients, electrode pops and paired losses. Each regime has a distinct feature budget and response range. Each suite has 291,840 missing voltages. The contact process blends new values with existing ones, with abrupt changes per electrode and periodic cap-wide resets. The predictor continues through those resets.

The worker sees one input at a time. The parent owns the targets, verifies the frozen files and loads only the protected prefix. The parent consumes a returned array, removes the exchange files and computes all errors before generating the next epoch. The worker checks input metadata and bytes and frozen state digests before and after calls. A two-epoch replay on fresh instruments checks exact repeatability. Finite samples, the amplitude bound and each lead's energy are mandatory at every commit. Quality failures are collected even when energy fails. The process split enforces the streaming interface for rule-following submissions. It does not sandbox hostile code with container privileges.

## Reference method and calibration

The solution eliminates observed samples and each whole-epoch Fourier stopband. It linearizes the actual multiscale measurement around a constrained estimate and includes the two response derivatives for each second. Local elimination of the response variables retains their coupling to voltage in the global step. Packet residuals share the specified high-precision fault count. The late steps also enforce energy in the local information metric. The next prediction uses the estimated common-average scalp rhythms. This maintains bounded state and never reads another epoch. A smooth fit alone loses slope and local peak fidelity. Aggressive deconvolution amplifies calibration and packet errors, which also disturb the clean-weighted neural representation.

The preliminary probes in `r1/calibration/` used independent development draws 176912, 43193, 25673 and 82014. The final five metrics, limits, solver and tests were hashed in `r1/locked.sha256` before drawing fresh seed 3601676141. The held-out verifier differs by that single seed assignment. Clean sources, masks, noise, faults and contact history are redrawn. Firmware widths and coordinate schedules remain fixed. No limit changes followed the fresh draw.

A second implementation in `r1/contract_check.py` checked both sets of 48 epochs including reflected filtering, boundary derivatives, reference updates, exact received positions and the two damaged precision packets per electrode-second. The maximum observed stopband sample residual from rounding was 2.06e-7. The audit checks the float32 rounding bound on the norm of the projected error. A preliminary samplewise diagnostic had used 2e-7, which is not a bound on the peak of an orthogonal projection. This diagnostic is separate from the public energy test. Five derivative rows per scale matched automatic differentiation within 2.24e-7. See `r1/contract-audit.log`.

## Quality receipts

Values and limits below use millionths. Headroom is 100 times one minus the unrounded value divided by its limit. Both suites passed every individual and pooled comparison. The full range was 16.13% to 22.62%. The pooled ceilings are stricter than the means of the corresponding regime ceilings.

| Widths | Error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| 36/40/32 | voltage | 118 | 95.527 | 19.04% | 94.859 | 19.61% |
| 36/40/32 | slope | 52 | 42.112 | 19.02% | 41.803 | 19.61% |
| 36/40/32 | rhythm | 44 | 35.756 | 18.74% | 35.376 | 19.60% |
| 36/40/32 | local_peak | 352 | 285.328 | 18.94% | 283.406 | 19.49% |
| 36/40/32 | representation | 35.4 | 28.458 | 19.61% | 28.355 | 19.90% |
| 40/40/44 | voltage | 120 | 96.233 | 19.81% | 97.767 | 18.53% |
| 40/40/44 | slope | 53.5 | 42.955 | 19.71% | 43.638 | 18.43% |
| 40/40/44 | rhythm | 45.4 | 36.518 | 19.56% | 37.047 | 18.40% |
| 40/40/44 | local_peak | 340 | 273.366 | 19.60% | 277.287 | 18.45% |
| 40/40/44 | representation | 34 | 27.230 | 19.91% | 28.065 | 17.46% |
| 32/36/40 | voltage | 134 | 112.389 | 16.13% | 104.344 | 22.13% |
| 32/36/40 | slope | 59 | 49.384 | 16.30% | 45.847 | 22.29% |
| 32/36/40 | rhythm | 50 | 41.578 | 16.84% | 38.689 | 22.62% |
| 32/36/40 | local_peak | 398 | 332.618 | 16.43% | 310.118 | 22.08% |
| 32/36/40 | representation | 47 | 37.347 | 20.54% | 37.564 | 20.08% |
| 40/32/36 | voltage | 106 | 85.218 | 19.61% | 85.747 | 19.11% |
| 40/32/36 | slope | 47.5 | 38.062 | 19.87% | 38.452 | 19.05% |
| 40/32/36 | rhythm | 40.5 | 32.756 | 19.12% | 32.848 | 18.89% |
| 40/32/36 | local_peak | 303 | 244.912 | 19.17% | 244.213 | 19.40% |
| 40/32/36 | representation | 33 | 26.723 | 19.02% | 26.410 | 19.97% |
| Pooled | voltage | 117 | 97.342 | 16.80% | 95.679 | 18.22% |
| Pooled | slope | 52 | 43.128 | 17.06% | 42.435 | 18.39% |
| Pooled | rhythm | 44 | 36.652 | 16.70% | 35.990 | 18.20% |
| Pooled | local_peak | 341 | 284.056 | 16.70% | 278.756 | 18.25% |
| Pooled | representation | 36.6 | 29.940 | 18.20% | 30.098 | 17.76% |

## Repeatability and resources

Each repeat reproduced all 48 waveform SHA-256 values and all 240 epoch metrics in its suite. The largest absolute lead mean-square deviation was 1.385e-08 against the hard tolerance of 2e-7. The times cover the full test script including initialization, integrity checks and scoring. The slowest oracle took 70.367 seconds, giving 8.53× headroom.

| Suite | Run | Reward | Seconds | Time factor | Worker RSS MiB | Cgroup peak MiB |
|---|---|---:|---:|---:|---:|---:|
| dev | 1 | 1.0 | 70.367 | 8.53× | 588.53 | 687.27 |
| dev | 2 | 1.0 | 58.278 | 10.30× | 589.02 | 687.95 |
| fresh | 1 | 1.0 | 67.730 | 8.86× | 589.86 | 686.66 |
| fresh | 2 | 1.0 | 58.120 | 10.32× | 589.42 | 689.46 |

## Private controls

Each implemented control produced complete numeric results. The strong control uses the full history, both physical derivatives, exact energy, all scales, robust packet support and joint coarse registration. It alternates calibrated response and voltage updates during fine refinement with twelve final precision iterations. It satisfies recording integrity but misses all five ceilings in every regime. The static version retains full joint inversion within epochs and omits the predictor. The two-epoch version keeps just the two latest predictor contributions. Their first one and three outputs respectively match the oracle byte for byte in every regime. All diverge immediately once an omitted term is required. The standalone estimator uses the received waveform, a colored spectral prior, exact band and energy through the correct API. The no-op leaves the starter untouched.

| Control | Reward | Seconds | Failed regimes | Failed pooled axes | Epochs with integrity errors |
|---|---:|---:|---:|---:|---:|
| strong_competent_baseline | 0.0 | 90.184 | 4/4 | 5/5 | 0 |
| decoupled_or_static | 0.0 | 73.057 | 4/4 | 5/5 | 44 |
| two_epoch_history | 0.0 | 62.613 | 4/4 | 5/5 | 36 |
| standalone_bypass | 0.0 | 22.050 | 4/4 | 5/5 | 0 |
| nop | 0.0 | 2.650 | — | — | — |
| r0_winner | 0.0 | 549.065 | 4/4 | 5/5 | 0 |

The no-op raised the starter's missing-receiver exception. All other controls fail on quality alone. The table gives individual and pooled errors in millionths for the two primary challenges.

| Control | Widths | Voltage | Slope | Rhythm | Local peak | Representation |
|---|---|---:|---:|---:|---:|---:|
| r0_winner | 36/40/32 | 190885.187 | 81108.777 | 74271.309 | 562321.112 | 62412.759 |
| r0_winner | 40/40/44 | 213434.810 | 92148.952 | 84600.531 | 603229.306 | 67903.371 |
| r0_winner | 32/36/40 | 160011.589 | 68350.300 | 61655.467 | 471248.290 | 56162.556 |
| r0_winner | 40/32/36 | 203253.018 | 88818.016 | 80165.109 | 578845.847 | 67508.527 |
| r0_winner | Pooled | 191896.151 | 82606.511 | 75173.104 | 553911.139 | 63496.803 |
| strong_competent_baseline | 36/40/32 | 849.791 | 371.690 | 323.483 | 2545.899 | 262.177 |
| strong_competent_baseline | 40/40/44 | 851.018 | 378.909 | 327.248 | 2393.611 | 250.445 |
| strong_competent_baseline | 32/36/40 | 760.442 | 331.679 | 286.934 | 2236.943 | 263.147 |
| strong_competent_baseline | 40/32/36 | 764.565 | 339.151 | 298.405 | 2175.023 | 246.912 |
| strong_competent_baseline | Pooled | 806.454 | 355.357 | 309.018 | 2337.869 | 255.670 |

## Reproduction and hygiene

Build the environment under `bmebench-a-bme-166-neurips-mage-towards-generalizable:r1`. The private `gate` accepts mode, suite (dev or fresh) and run number. Each invocation uses Docker with automatic container removal, network disabled, two CPUs and a 3 GiB cgroup limit. The sole workspace check is the public smoke test. Gate receipts live under `r1/<mode>-<suite>-<run>/`. Run `python3 report.py` to verify the evidence. The public inventory and anonymity audit are recorded in PUBLIC-HANDOFF.md. The Round 1 image was removed after verification.
