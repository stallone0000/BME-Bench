# Role A engineering report

## Scope and execution

The task extends the serial RT contour pipeline. It measures anatomy on controlled neck phantoms and does not prescribe treatment. The full-text rationale and source correspondence are in PROVENANCE.md. Each trial processes 144 individual histories with 720 acquired CBCT volumes in polar sampling. One observation contains 33 HU samples per ray across 18–22 axial planes and 72–88 angles. The planning skin, jaw landmark, nominal perforated shell and paired lateral target fronts are known.

A translated, evolving polygonal surface is intersected with rays in scanner space. Partial volume mixes tissue and an elastically displaced shell. Detector rings, streaks, correlated landmark errors, shading, finite resolution, noise and missing sectors obscure the edge. The twelve regimes emphasize diffuse loss, focal regression, swelling, noisy blur, setup and bone mismatches, wide truncation, dense contact, streak bursts, mixed reversal, noisy truncation, combined misalignment and dropout, and dense-shell blur with focal loss. Each mixes all three horizons with independent anatomy. Measurements require angular detail, pointwise registration, 3D target exposure, sector maxima and longitudinal area change to coexist on a single surface. A threshold edge can land on the shell. Excess smoothing can flatten a focal loss or bias a sector maximum.

The worker obtains contours only through helpers.recover. Its output is validated, then the verifier constructs a separate fixed copy of the geometry code from the hash-checked starter prefix. Geometry runs twice per history on estimates and truth. helpers.measure uses original slice spacing, z clipping, mandible location, neck trimming, signed split and 3D KD queries. get_slopes decodes actual fractions for the batched slope. geometry_check.py independently checked analytical cylinders, target crossings including contact, brute-force distances on irregular surfaces, polygon areas, trends and malformed outputs. Harbor TaskConfig parsed task.toml. No end-to-end agent trial was used.

## Engineering decisions

The reference estimates concentric interference on detached portions of the profiles, fits local axial amplitudes, compares contact and separated polymer models, corrects paired landmark motion and regularizes changes with spatial curvature and a fraction-dependent prior. The independent spline baseline estimates rings from centered tail samples with cubic basis functions and spatial shrinkage, solves sub-voxel tissue transitions by iteratively reweighted fits with moving polymer, estimates translation robustly, resamples the registered contour and fills gaps with spatial and temporal estimates. Both see only the documented arrays.

An early phantom without coherent rings failed to discriminate these methods. A pre-optimization development validation on seed 923587 took 129 s under contention. Factoring trigonometric basis functions and compiling the profile fit reduced that pilot to 49 s. It was a development diagnostic. The final independent seed is the first 32 bits of SHA-256 of the task ID followed by /final-independent, in big-endian order. The final thresholds were frozen before running that seed.

## Pooled error and headroom

Headroom is 100 × (limit − error) / limit. The six pooled axes bind. Regime and single-point safeguards are separate vetoes. Numbers below are rounded for display only.

| Axis | Limit | Dev | Margin | Independent | Margin | Regime cap | Worst dev | Worst independent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Skin | 0.172 | 0.13779286 | 19.89% | 0.14030219 | 18.43% | 0.202 | 0.1592346 | 0.1722901 |
| Detail | 0.068 | 0.05468674 | 19.58% | 0.05485112 | 19.34% | 0.084 | 0.0682691 | 0.0670053 |
| Target | 0.179 | 0.14252118 | 20.38% | 0.14595127 | 18.46% | 0.209 | 0.1657145 | 0.1818030 |
| Mask | 0.172 | 0.13851242 | 19.47% | 0.13503801 | 21.49% | 0.204 | 0.1611532 | 0.1691400 |
| Area | 0.188 | 0.14699548 | 21.81% | 0.14939673 | 20.53% | 0.220 | 0.1770388 | 0.1962303 |
| Trend | 0.188 | 0.14354049 | 23.65% | 0.15977529 | 15.01% | 0.260 | 0.1667924 | 0.2047197 |

| Pointwise veto | Limit mm | Dev max | Independent max |
|---|---:|---:|---:|
| Surface | 4.5 | 3.68111847 | 2.45053330 |
| Missed protrusion | 3.5 | 1.54993206 | 1.92655608 |

| Run | Seed | Reward | Elapsed s | Peak MiB | Timeout factor |
|---|---:|---:|---:|---:|---:|
| finaldev2 | 31071 | 1.0 | 58 | 171.5 | 10.3× |
| finaldev3 | 31071 | 1.0 | 48 | 177.6 | 12.5× |
| unseen1 | 288432573 | 1.0 | 54 | 177.8 | 11.1× |
| unseen2 | 288432573 | 1.0 | 61 | 177.8 | 9.8× |

All six pooled values, all 72 per-regime values and both maxima matched exactly across repeats on each seed. Elapsed time includes worker initialization. Memory is the container cgroup peak. The 600 s verifier ceiling is a guard only.

## Controls

| Control | Reward | Skin | Detail | Target | Mask | Area | Trend | Regimes over ≥2 caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | — | interface |
| standalone_bypass | 0.0 | — | — | — | — | — | — | interface |
| decoupled_or_static | 0.0 | 2.2695331 | 2.2193364 | 1.7423045 | 1.9824955 | 3.8934387 | 3.5467275 | 12 |
| strong_competent_baseline | 0.0 | 0.1843303 | 0.0563761 | 0.1855653 | 0.1832644 | 0.2912175 | 0.2867134 | 7 |

The untouched module and the standalone segmentation program both leave the core entry point unimplemented. The standalone program passed its own shape smoke. The static control uses a single air transition and planning fallback. The full baseline failed pooled Skin, Target, Mask, Area, Trend. Its maximum surface and protrusion errors were 6.778409 and 1.606227 mm. It violated at least two regime caps in 7 regimes.

| Zero-based regime | Strong baseline cap violations |
|---|---|
| 0 | Area |
| 1 | none |
| 2 | Area, Trend |
| 3 | Skin, Target, Mask, Area, Trend |
| 4 | Area |
| 5 | Area |
| 6 | Area, Trend |
| 7 | Area |
| 8 | Skin, Mask, Area, Trend |
| 9 | Skin, Target, Mask, Area |
| 10 | Skin, Area, Trend |
| 11 | Skin, Target, Mask, Area, Trend |

## Reproduction

Run bash build.sh from this folder. Run bash gate.sh oracle 31071 and bash gate.sh oracle 288432573 twice each. Replace oracle by a control name with seed 31071 for the negative controls. The runner mounts the private control directory, solution and tests outside the image, uses the prescribed tag, two CPUs, thread limits, 3 GiB memory and no network, and changes only the test seed in the temporary verifier for independent validation. Logs in runs retain unrounded per-regime values. The image can be removed after verification.
