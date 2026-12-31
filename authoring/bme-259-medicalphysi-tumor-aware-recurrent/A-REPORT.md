# Role A validation

## System and grounding

Stage 0 passed. The pinned code includes a five-level gated encoder, skip decoder, flow head, transform layers and a 4 MiB model. The offline CPU route on the authorized ARM64 image is sufficient. No GPU slot, extra installation, training, patient files or external model is needed. The manuscript, commit, cited edition, exact source ranges and adaptations are in PROVENANCE.md.

The trusted verifier runs two recurrent steps on each pair from the frozen network prefix with original learned kernels. Each step conditions on the two masks and two CT channels, propagates encoder states and resamples the original moving observations. A separate process executes the submitted Registration.refine inside networks.py. Only two raw residual velocity fields return to the scoring process. It checks type/shape and values across this boundary, integrates both signs and composes on top of its own initial fields using the vendored VecInt and SpatialTransformer. Upstream Jacobian code acts on the result in both directions. Changing frozen code, leaving networks.py untouched or writing an independent script cannot produce a passing registration. The worker shares the container and the service assumes compliance with the interface.

Each suite draws 24 32³ pairs. In order, dominant stresses include shift, stretch, torsion, diaphragm excursion, noise, reduced contrast, high gain with clipping, streak, mixed artifact, bulky mass, mediastinal involvement and combined motion/scan shift. Each profile couples multiple effects. The hidden coordinate map and healthy fields give dense truth despite unpaired lesions. Anisotropic mass shapes and positions, texture, noise, organ dimensions, offsets and motion phases vary with seed. The metric split exposes the trade between local rigidity, adjacent localization, vascular and lung alignment and healthy smoothness. These results apply only to synthetic volumes.

The oracle fits a multiscale symmetric intensity model and spatial bias with low-frequency deformations and curvature regularization. It estimates local rigid translations on both supports, factors the residual against the frozen reverse estimate, corrects composition error and projects reverse drift in moving coordinates. No ground truth or seed access is used. The smoke exercises one shape only. The audit covered static pair order, physical units, grid conventions, interpolation, mask ties, differences, aggregation, direct comparisons and safety on the outer boundary.

## Mechanical runs

The authorized dev tag bmebench-a-bme-259-medicalphysi-tumor-aware-recurrent:dev was built from environment. The installed Harbor TaskConfig accepted the TOML. Both starter and oracle passed smoke. All 34 parameter tensors matched the original checkpoint by name and value. The private run.sh records exact CPU, thread, memory and network flags. Test runs used fresh disposable containers and the same tests/test.sh entry point as Harbor. The private stress.py substitutes only the two seeds (4928671 and 8190257 in place of 221 and 333). These are independent realizations of the same twelve profiles. Raw measurements are in logs/. Both repeat pairs matched exactly on all metrics and safety values.

| Run | Wall s | Peak MiB | Reward |
|---|---:|---:|---:|
| dev1 | 97 | 936.32 | 1.0 |
| dev2 | 96 | 928.55 | 1.0 |
| fresh1 | 79 | 933.59 | 1.0 |
| fresh2 | 85 | 934.64 | 1.0 |
| nop | 7 | 303.99 | 0.0 |
| standalone_bypass | 7 | 304.10 | 0.0 |
| decoupled_or_static | 24 | 780.61 | 0.0 |
| strong_competent_baseline | 63 | 926.94 | 0.0 |

Peak is the cgroup memory.peak reading including the worker. GPU use was zero. The 600 s budget gives 6.19× the slowest clean wall time under shared host load. Wall time is measured around the entire test shell in whole seconds. The verifier uses no speed score.

## Pooled binding axes

Margin is 100 × (limit − observation) / limit. Percentages are computed before display rounding.

| Axis | Limit | Development | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Normal mm | 3.12 | 2.535558 | 18.73% | 2.516676 | 19.34% |
| Tubular mm | 2.53 | 2.057015 | 18.70% | 1.962488 | 22.43% |
| Shell mm | 4.75 | 3.867712 | 18.57% | 3.795006 | 20.11% |
| Lung error | 0.00335 | 0.002713065 | 19.01% | 0.002653666 | 20.79% |
| Lesion distortion | 0.0142 | 0.01148446 | 19.12% | 0.01112084 | 21.68% |
| Bending | 0.0596 | 0.04843984 | 18.73% | 0.04772378 | 19.93% |

## Worst regime means

Each cell uses the maximum over regimes for that column, regardless of which regime produced it. Four worst-case axes stay in the target band on both suites. The independent lung and lesion maxima have margins of 24.52% and 26.49%. Both remain below 28%. Limits were fixed before drawing the independent cases and were left unchanged.

| Axis | Limit | Development | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Normal mm | 3.7 | 2.954492 | 20.15% | 3.139853 | 15.14% |
| Tubular mm | 3.18 | 2.550111 | 19.81% | 2.671444 | 15.99% |
| Shell mm | 5.95 | 4.892434 | 17.77% | 5.052277 | 15.09% |
| Lung error | 0.0043 | 0.003403975 | 20.84% | 0.003245646 | 24.52% |
| Lesion distortion | 0.022 | 0.01816498 | 17.43% | 0.01617261 | 26.49% |
| Bending | 0.081 | 0.06655699 | 17.83% | 0.06769551 | 16.43% |

## Individual invariants

| Suite | Minimum det | Maximum det | Lowest Dice | Highest native distortion | Failing pairs |
|---|---:|---:|---:|---:|---:|
| dev1 | 0.318850 | 2.403559 | 0.978193 | 0.031773 | 0 |
| fresh1 | 0.369770 | 2.554544 | 0.978816 | 0.027937 | 0 |
| decoupled_or_static | 0.719050 | 1.310976 | 0.828380 | 0.078712 | 12 |
| strong_competent_baseline | 0.336037 | 4.703680 | 0.959925 | 0.132090 | 24 |

Both oracle suites had zero folds, zero invalid velocity pairs and zero failed regimes. These safety gates use absolute bounds (determinants 0.15 to 3.2, Dice at least 0.80 and single native distortion at most 0.045), separate from the six optimized axes.

## Controls

The nop leaves the workspace untouched. The standalone control supplies a Fourier phase-correlation estimator outside the network. Both hit the integration gate before scoring. The static control uses thoracic tissue centroids after lesion exclusion with approximate warm-start cancellation. The strong control uses three joint forward/reverse multiresolution robust optimizations with an interpolated control lattice, masked smoothing, intensity normalization, membrane and bending costs, extra regularization in affected tissue, soft rigid projection, numerical velocity correction and a second composition residual.

| Pooled control | Normal | Tubular | Shell | Lung | Distortion | Bending |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 15.27325 | 14.07601 | 14.17752 | 0.0678047 | 0.02847523 | 0.0165529 |
| strong_competent_baseline | 3.21737 | 2.708667 | 3.602616 | 0.003516373 | 0.0563161 | 0.08071179 |

The strong control failed 5 pooled axes and 12 regimes. In 5 regimes it exceeded at least two distinct per-regime limits simultaneously, before any individual invariant.

| Regime | Strong control errors over the cap |
|---|---|
| 1 | Lesion distortion |
| 2 | Lesion distortion |
| 3 | Lesion distortion |
| 4 | Lesion distortion |
| 5 | Lung error, Lesion distortion, Bending |
| 6 | Lesion distortion |
| 7 | Normal mm, Tubular mm, Lung error, Lesion distortion, Bending |
| 8 | Lesion distortion |
| 9 | Normal mm, Lung error, Lesion distortion, Bending |
| 10 | Lesion distortion |
| 11 | Lesion distortion, Bending |
| 12 | Tubular mm, Lesion distortion, Bending |
