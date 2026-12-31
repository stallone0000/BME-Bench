# Role A evaluation

## Task and grounding

The instrument samples a tracked 6 by 4 RGB array at 30 Hz for 24 seconds. A nonlinear optical phantom superposes changing absorption, spatially varying perfusion, nuisance motion, multiplicative lighting, camera noise, quantization and asynchronous local occlusion. Two neutral strips observe imperfect illumination proxies. Each run synthesizes 672 independent clips, or 483,840 frames, in bounded memory. The latent waveform changes in amplitude and harmonic shape. Its fundamental follows both slow and respiratory rate modulation. This is a synthetic instrument task, with no clinical efficacy claim.

The student must finish the optical and prediction extensions in the two upstream-derived modules. The fixed code maps raw sensor data through the five-frame difference stem. The first extension supplies a tile field. Spatial attention pools this into quadrants, then four shifted history batches undergo a shared selective scan, triangular recombination and complex frequency residual. Only those four output channels enter the prediction extension. The parent executes the two immutable prefixes after checking their hashes. It passes numeric arrays to separate Python interpreters, keeping the reference signals in the parent. An extra standalone solution cannot substitute for either stage. This separation enforces the data path for ordinary submissions. It is not a security sandbox against hostile root code.

See PROVENANCE.md for the exact mapping and accompanying license records. The CPU specialization avoids training and the CUDA extension. The original forward methods were parsed directly from the read-only checkout in check_port.py and run with the calibrated projections. Maximum absolute differences for the frame stem and spatial attention were zero. The scan differed by 1.15e-7 and the recombined block by 8.09e-8 or less, consistent with the original scan's float32 cast. The spectral calculation matched complex arithmetic within 2.8e-16. A scaled truth trace with a half-bpm offset reproduced the five expected scores to 3.4e-16. See logs/port.

## Reference

The optical stage estimates differential colour, then separates tile-specific response from common time-varying transfer. It iteratively rejects occlusion, estimates the shared transfer outside the pulse band and corrects for measurement error in the reference strips. Local residual dispersion sets the gate. The head follows a spectral ridge, initializes a continuous phase and alternates robust harmonic regression with banded second-difference regularization for amplitude and phase. Retaining harmonics helps pulse slopes but admits noise. Stronger smoothing stabilizes rates while suppressing real changes in rate and amplitude. The metric set measures each consequence separately.

## Verification

Each entry is a new offline Docker container on the authorized ARM64 image with two CPUs, two library threads, no GPU and a hard 3 GiB memory and swap limit. The final dev image is bmebench-a-bme-275-aaai-rhythmmamba-fast-lightweight:dev. Build from the environment directory. The private run.sh accepts a control directory name or oracle, suite dev or fresh, and a log filename. It applies the solution or control, runs the verifier and reads the cgroup memory peak. The oracle additionally runs the schema smoke. No timing measurement enters scoring.

The development seed is 952071. The fresh suite changed only the seed to 381590271 after freezing the implementation and thresholds. Both run pairs produced identical fields and predictions within their respective suites. The digest covers every returned array in order. The stress check tests new draws under the same twelve physical profiles.

| Run | Reward | Verification seconds | 600 s / time | Peak MiB | Output SHA-256 |
|---|---:|---:|---:|---:|---|
| dev1 | 1.0 | 38.833 | 15.45× | 173.94 | a14f8305ff61c96ec30e20db6536a4d85d78795c2bcce6ffca84d879651ee3ee |
| dev2 | 1.0 | 32.696 | 18.35× | 174.24 | a14f8305ff61c96ec30e20db6536a4d85d78795c2bcce6ffca84d879651ee3ee |
| fresh1 | 1.0 | 25.242 | 23.77× | 174.08 | 6afd7f3cb0b8cbf2d564b2465af944237b85eba0823a2f821751fc6709c55169 |
| fresh2 | 1.0 | 28.042 | 21.40× | 174.45 | 6afd7f3cb0b8cbf2d564b2465af944237b85eba0823a2f821751fc6709c55169 |

## Continuous and hard checks

Headroom is 100 × (cap − error) / cap. Worst denotes the largest of the twelve regime means on each axis. All comparisons use full precision.

| Lock | Axis | Cap | Dev error (headroom) | Fresh error (headroom) |
|---|---|---:|---:|---:|
| pooled | Waveform | 0.265 | 0.213244 (19.53%) | 0.213873 (19.29%) |
| pooled | Slope | 0.34 | 0.274205 (19.35%) | 0.275352 (19.01%) |
| pooled | Amplitude | 0.103 | 0.083534 (18.90%) | 0.084747 (17.72%) |
| pooled | Rate | 2.1 | 1.690151 (19.52%) | 1.690884 (19.48%) |
| pooled | Rate change | 3.18 | 2.568552 (19.23%) | 2.543641 (20.01%) |
| worst | Waveform | 0.328 | 0.260451 (20.59%) | 0.254000 (22.56%) |
| worst | Slope | 0.421 | 0.338290 (19.65%) | 0.335058 (20.41%) |
| worst | Amplitude | 0.126 | 0.104328 (17.20%) | 0.098258 (22.02%) |
| worst | Rate | 2.71 | 2.159750 (20.30%) | 2.075702 (23.41%) |
| worst | Rate change | 4.04 | 3.209590 (20.55%) | 3.111369 (22.99%) |

| Hard check | Required per run | Dev 1 and 2 | Fresh 1 and 2 |
|---|---:|---:|---:|
| Unchanged cores | 2 | 2 | 2 |
| Finite fields in range and shape | 672 | 672 | 672 |
| Valid signed waveform, nondegenerate | 672 | 672 | 672 |
| Valid rate and slew including margins | 672 | 672 | 672 |
| Regime inequalities | 60 | 60 | 60 |
| Pooled inequalities | 5 | 5 | 5 |

## Mechanical controls

W, S, A, R and D denote waveform, slope, amplitude, rate and rate change. The last column counts regimes violating at least two local ceilings. A dash means the required extension was missing.

| Control | Reward | W | S | A | R | D | ≥2 failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | — |
| standalone_bypass | 0.0 | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 0.680834 | 0.755843 | 0.214798 | 9.478713 | 5.499851 | 12 |
| strong_competent_baseline | 0.0 | 0.354741 | 0.411609 | 0.132048 | 2.979662 | 4.716845 | 11 |

The untouched starter and standalone alternative both reach the missing optical hook. The direct RGB overlap-add chrominance estimator itself returned finite arrays in a separate check across all twelve profiles. The static control subtracts the neutral reference, applies a fixed chromatic projection and estimates a single Welch rate. The strong control uses overlapping local robust ridge fits with linear and quadratic motion terms, a chart regressor, residual-weighted spatial attention, a dynamic programming ridge, complex demodulation, phase refinement and harmonic shrinkage. Both integrated controls completed all 672 clips without a schema failure. The strong control failed all five pooled axes.

| Strong baseline regime | W | S | A | R | D | Violations |
|---|---:|---:|---:|---:|---:|---|
| 0 Dim desk | 0.347348 | 0.411028 | 0.137124 | 2.562067 | 4.033505 | W, A |
| 1 Crossing LED | 0.381139 | 0.439020 | 0.144524 | 3.159837 | 4.915974 | W, S, A, R, D |
| 2 Recovery | 0.338294 | 0.386718 | 0.126055 | 2.931908 | 4.712997 | W, A, R, D |
| 3 Partial cover | 0.319778 | 0.370879 | 0.119269 | 2.637629 | 4.310707 | D |
| 4 Low perfusion | 0.331696 | 0.399572 | 0.125649 | 2.831247 | 4.536563 | W, R, D |
| 5 Vigorous nod | 0.355567 | 0.415300 | 0.125206 | 3.113565 | 5.072453 | W, R, D |
| 6 White balance cycle | 0.331581 | 0.392394 | 0.124526 | 2.691623 | 4.308370 | W, D |
| 7 Changing gain | 0.471074 | 0.513858 | 0.169683 | 4.228611 | 6.249058 | W, S, A, R, D |
| 8 Near harmonic | 0.354587 | 0.426450 | 0.127441 | 2.981027 | 4.567295 | W, S, A, R, D |
| 9 High ISO | 0.331767 | 0.379376 | 0.126416 | 2.741464 | 4.438184 | W, A, R, D |
| 10 Speech | 0.359350 | 0.419446 | 0.136044 | 2.946579 | 4.669424 | W, A, R, D |
| 11 Repeated rises | 0.334710 | 0.385269 | 0.122635 | 2.930384 | 4.787613 | W, R, D |

## Contract audit

The published contract fixes exposure centers, row and column origins, log units, colour order, sensor clipping and rounding, quadrants, history resets, boundary handling, clip independence, the full-clip slew and range checks, normalization, the exact interior, all valid window starts, mean weights and inclusive thresholds. There is no peak-selection tie or scoring alignment search. One public interface smoke is present. PUBLIC-HANDOFF.md records the public hashes. The controls establish a numerical difficulty floor. No blind frontier-agent trial was run by Role A.
