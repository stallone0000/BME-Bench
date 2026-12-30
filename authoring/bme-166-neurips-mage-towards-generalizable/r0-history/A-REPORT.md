# Role A report • T07_NRE

## System

The task extends the frozen patch front end of a real EEG representation model with a receiver. A seeded phantom drives 19 electrodes at 200 Hz. Each regime has three independent four-second epochs. Quasi-static dipoles project modulated oscillators, colored background and transient deflections onto a curved cap. Artifact-free targets have a defined epoch passband. One stream loses 40% of its samples. The second carries partial noisy multiscale measurements of a smoothed waveform with unflagged, correlated packet faults. This is a reconstruction benchmark on phantoms. It makes no clinical performance claim.

The mandatory path executes the supplied convolutions, spectral projection and learned offsets at all three scales for measurement. The real six-layer temporal and spatial attention encoder and time/magnitude/phase weighting network run on clean and restored data during grading. Both streams must agree with the same waveform. Smoothing the estimate can protect slow rhythms while suppressing deflections and corrupting the slope and latent responses. Amplifying high frequencies can instead magnify packet faults.

The method in backbone.py is the only receiver entry point. The solver installs its inverse inside that class. It eliminates intact samples and Fourier stopband constraints jointly over each four-second lead. A smooth constrained initialization precedes successive robust linearizations of the temporal and spectral branches, including their normalizations. The filter couples adjacent patches. The final information matrices combine all three scales and share the one-second fault budget. No fitted parameters, offline lookup table or seed-specific branch is used. Five analytic Jacobian rows per scale agreed with automatic differentiation within 2.24e-7 absolute error. See derivative.log.

The verifier checks hashes of the frozen code prefix, loader, parameter bytes and layout. It computes targets in a separate interpreter from the submitted receiver and accepts fixed-size float32 samples. It checks exactly preserved finite entries, finite outputs, peak magnitude at most 12, and required dimensions. There are 12 calls, 36 epochs and 218,880 missing scalar values per suite. Every discrete check must pass on every call. The benchmark assumes a rule-following receiver. Same-container process separation is not a hostile-code sandbox.

## Locked scores

The development seed is 4141. The new independent seed is 2881753569. Only the generator seed differs in heldout/verify.py. Phantom sources, erasures and side corruption are redrawn. Each regime keeps its firmware and acquisition settings. Rows below use millionths of native metric units. Individual ceilings apply after dividing each regime error by its published noise factor. Worst means the largest such value. Headroom is 100 times (limit minus value) divided by limit.

| Lock | Metric | Ceiling | Dev | Dev margin | Held out | Held out margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | Voltage | 98 | 79.814 | 18.56% | 80.408 | 17.95% |
| pooled | Slope | 47 | 37.932 | 19.29% | 38.097 | 18.94% |
| pooled | Rhythm | 38 | 30.908 | 18.66% | 31.215 | 17.86% |
| pooled | Local peak | 265 | 215.280 | 18.76% | 216.237 | 18.40% |
| pooled | Representation | 25.5 | 20.525 | 19.51% | 20.669 | 18.94% |
| worst | Voltage | 130 | 105.048 | 19.19% | 107.201 | 17.54% |
| worst | Slope | 61 | 49.299 | 19.18% | 50.177 | 17.74% |
| worst | Rhythm | 51 | 41.057 | 19.50% | 41.469 | 18.69% |
| worst | Local peak | 358 | 289.337 | 19.18% | 297.242 | 16.97% |
| worst | Representation | 33 | 26.390 | 20.03% | 27.158 | 17.70% |

## ARM64 execution

CPU inference uses the authorized neuro-signal base. No GPU or additional packages are required. The gate script uses docker run --rm with the network disabled, two CPUs and a three GiB hard limit. These are direct Docker executions of the Harbor scripts. The wall time covers test.sh and the peak is cgroup memory.peak for the container. Repeated outputs matched byte for byte on all 12 calls on each suite, including metrics and reconstruction hashes.

| Run | Reward | Seconds | Peak MiB | Timeout ratio |
|---|---:|---:|---:|---:|
| Dev 1 | 1.0 | 60.004 | 695.66 | 10.00× |
| Dev 2 | 1.0 | 41.262 | 698.12 | 14.54× |
| Held out 1 | 1.0 | 41.206 | 699.48 | 14.56× |
| Held out 2 | 1.0 | 47.914 | 695.45 | 12.52× |

## Controls

The standalone control installs the full numerical baseline independently and leaves the upstream receiver untouched. The static control performs stationary Gaussian interpolation with the known passband. The strong control uses an exact Fourier null space, a conditional smoothness prior, whitening by the restricted filter Gram matrix, full upstream autodifferentiation and six graduated packet-robust L-BFGS fits with strong Wolfe search and up to 420 iterations. It uses both precision levels and every scale. The controls are in a-controls/. Results below are from the final image. Earlier experiments under calibration/ are superseded.

| Control | Reward | Seconds | Peak MiB | Pooled failures | Regimes failing at least two axes |
|---|---:|---:|---:|---:|---:|
| nop | 0.0 | 5.605 | 614.00 | Receiver absent | No valid output |
| standalone_bypass | 0.0 | 4.200 | 614.54 | Receiver absent | No valid output |
| decoupled_or_static | 0.0 | 10.259 | 685.84 | 5/5 | 12/12 |
| strong_competent_baseline | 0.0 | 171.545 | 945.43 | 5/5 | 10/12 |

### Strong control by regime

Individual errors below are noise-adjusted, in millionths. The pooled row is unadjusted. Regime indices match tests/phantom.py. Full floating-point numbers and hashes are in the corresponding run logs.

| Regime | Voltage | Slope | Rhythm | Local peak | Representation | Failed axes |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 270.428 | 128.011 | 109.761 | 738.088 | 68.817 | 5 |
| 1 | 266.429 | 125.889 | 107.691 | 724.239 | 70.186 | 5 |
| 2 | 229.788 | 107.889 | 97.356 | 605.375 | 64.340 | 5 |
| 3 | 180.199 | 86.291 | 75.963 | 494.991 | 50.769 | 5 |
| 4 | 225.172 | 107.826 | 86.450 | 635.280 | 56.180 | 5 |
| 5 | 153.580 | 72.294 | 62.547 | 392.429 | 43.541 | 5 |
| 6 | 123.135 | 57.788 | 48.428 | 350.163 | 33.154 | 1 |
| 7 | 126.912 | 60.051 | 51.071 | 342.221 | 31.983 | 1 |
| 8 | 201.918 | 96.593 | 83.902 | 528.858 | 54.195 | 5 |
| 9 | 151.440 | 71.240 | 58.382 | 415.012 | 41.828 | 5 |
| 10 | 150.093 | 72.542 | 59.726 | 414.336 | 40.583 | 5 |
| 11 | 144.924 | 67.938 | 57.219 | 396.950 | 35.697 | 5 |
| pooled | 180.019 | 85.346 | 72.896 | 487.882 | 47.951 | 5 |

The original single-precision-level design was too forgiving. Adding interrupted feature packets, filtering and precision differences made the waveform inverse depend on both accurate feature derivatives and robust support estimation. A preliminary regime normalization had inadequate headroom on one firmware. The final calibration changed the high-precision telemetry floor and reset both locks before the independent seed draw. No actual frontier-agent trial was run. The strong numerical control is a measured proxy for difficulty.

Run numbers 6 and 7 are the final gate logs. The public inventory is in PUBLIC-HANDOFF.md and source details are in PROVENANCE.md.
