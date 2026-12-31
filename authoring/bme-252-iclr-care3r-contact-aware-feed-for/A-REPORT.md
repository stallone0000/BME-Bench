# Role A engineering report

## Fit and source integration

This CPU task extends the offline contact supervision engine in §3.2. At the verified commit this is a standalone, calibrated numerical subsystem with its own entry point. Training the 1B vision model would exceed the budget. Neither that model nor the 36.7 GB recordings are required to construct the geometric targets. The private provenance record gives the citation, year discrepancy, pending project-specific license terms and equation map. No weights or datasets were downloaded.

The fixed prefix of prepare.py contains the actual upstream bilinear sampler, unprojection, masked two-ring SVD fit, ray intersection, law-of-cosines discriminant, root feasibility checks and conditioned weighted median from care3r/data/prepare_esd_contact.py. The crop calibration, ignored label, all-state processing, no-anchor handling and exposure of plane parameters are adaptations. The edited restore stage supplies the geometry and side observations. The fusion stage consumes the resulting plane and candidates. The reference uses the conditioned median as branch evidence, with the intercept and projection directly setting axial placement. The grade process checks the prefix digest before executing this path. A separate vectorized evaluator recomputes the normal, intercept and gap on the output surface. The maximum absolute discrepancy in 768 comparisons against the SVD implementation was 2.85e-14 or less (runs/audit.log).

## Reconstruction and stress design

The phantom renders a moving quadratic patch and a curved blade with an unknown bend length. Eight corresponding points generate actual 3D ranges from the synchronized tip ray. Scale drift, gauge noise, mismatches, field bias, lens-relative tool motion and intervals without side data separate shape from absolute placement. The reference robustly fits the tissue with derivative regularization, estimates bend length across the clip with a shared shape penalty, searches ray locations and jointly refines clearance and residual scale after eliminating smooth stereo offset. It relaxes acceleration regularization around impact. This avoids trading a low mean tissue error for a misplaced tip or a bent shaft. Bounds are engineering checks on these phantoms. There is no inference of pressure or clinical validation.

Frames use integer pixel centers, no time wrap or padding, and synchronized timestamps. The public contract fixes the axial basis and station order, bilinear occupancy, reference frame, projection sign, threshold ties, aggregation levels and strict safety comparisons. One flat fixture exercises interface only. The worker receives numeric observations by pipe, with no reference arrays. Harbor runs verification in the main container. The separate process isolates numerical state but provides no security sandbox.

## Docker evidence

The exact development tag and cleanup command are recorded below. The base is the authorized ARM64 physics image. Docker ran offline with two CPUs, all four thread limits at two, a 3 GiB memory and swap ceiling, automatic removal and no GPU. The reference uses one BLAS thread for its small dense profile systems. Harbor TaskConfig accepted the manifest with GPU count zero. Tests ran directly in Docker using the Harbor paths. No live frontier-agent trial was run.

~~~sh
bash verify
bash controls
bash blindcheck
bash finish
docker rmi -f bmebench-a-bme-252-iclr-care3r-contact-aware-feed-for:dev
~~~

Development root 209 and independent holdout root 5821603 each generate 12 × 14 × 64 frames. The alternate verifier differs only in its root seed. The two runs per suite had identical full-precision per-regime scores and physical extrema. Sample logs are in runs/.
The holdout was first evaluated after freezing the algorithm, parameters and data generator. Every pooled axis and every physical limit passed. At the initial 0.096 mm per-regime near ceiling the held-out worst case had 13.21% headroom. Only this ceiling was revised to 0.099 mm to meet the fairness minimum. Thus the holdout is independent of solver tuning and contributed to final threshold calibration. The calibration logs distinguish original runs from repeat measurements. Preliminary evidence is retained in calibration/. A third root 94173063 in blind/ was first run after freezing both the solver and the revised ceilings. It uses the identical generator with independently drawn clips. The first blind run passed all comparisons and gave 14.4% worst far headroom at 0.087 mm. The final far guard was set to 0.089 mm, then the tests were repeated. The development, calibration and blind labels describe independence from the reference solver. The two worst-case thresholds used the additional observations. The generator, pooled thresholds and oracle stayed unchanged throughout the additional testing.

| Run | Reward | Grade seconds | 600 s factor | Peak MiB |
|---|---|---|---|---|
| dev1 | 1.0 | 85.390 | 7.03× | 108.53 |
| dev2 | 1.0 | 71.954 | 8.34× | 108.48 |
| fresh1 | 1.0 | 70.596 | 8.50× | 108.80 |
| fresh2 | 1.0 | 70.215 | 8.55× | 108.92 |
| blind1 | 1.0 | 66.539 | 9.02× | 109.04 |
| blind2 | 1.0 | 47.165 | 12.72× | 108.54 |
| nop | 0.0 | 49.831 | 12.04× | 87.02 |
| standalone_bypass | 0.0 | 34.259 | 17.51× | 87.31 |
| decoupled_or_static | 0.0 | 51.955 | 11.55× | 136.75 |
| strong_competent_baseline | 0.0 | 42.945 | 13.97× | 135.94 |

## Continuous ceilings

Headroom is 100 × (ceiling − measured error) / ceiling. Worst is the maximum of the 12 regime means independently for each axis.

| Lock | Axis | Limit | Dev | Margin | Calibration | Margin | Blind | Margin |
|---|---|---|---|---|---|---|---|---|
| pooled | Near | 0.079 | 0.0638688 | 19.15% | 0.0644920 | 18.36% | 0.0637689 | 19.28% |
| pooled | Far | 0.071 | 0.0572024 | 19.43% | 0.0563459 | 20.64% | 0.0591676 | 16.67% |
| pooled | Shape | 0.048 | 0.0389632 | 18.83% | 0.0388403 | 19.08% | 0.0392457 | 18.24% |
| pooled | Normal | 0.65 | 0.5303421 | 18.41% | 0.5121897 | 21.20% | 0.5310673 | 18.30% |
| pooled | Motion | 0.061 | 0.0495456 | 18.78% | 0.0501853 | 17.73% | 0.0492958 | 19.19% |
| worst | Near | 0.099 | 0.0763956 | 22.83% | 0.0833187 | 15.84% | 0.0743438 | 24.91% |
| worst | Far | 0.089 | 0.0706574 | 20.61% | 0.0682306 | 23.34% | 0.0744755 | 16.32% |
| worst | Shape | 0.063 | 0.0526284 | 16.46% | 0.0533562 | 15.31% | 0.0458311 | 27.25% |
| worst | Normal | 0.71 | 0.5805270 | 18.24% | 0.5475622 | 22.88% | 0.5935705 | 16.40% |
| worst | Motion | 0.077 | 0.0622289 | 19.18% | 0.0636390 | 17.35% | 0.0603361 | 21.64% |

The binding headroom on an axis is the smaller of its pooled and worst-case margins. This is the maximum fraction by which both ceilings could be tightened together. The blind near and shape regime guards have 24.91% and 27.25% reserve respectively. Their pooled ceilings bind first. All individual reserves are at least 15% and below 28%.

| Suite | Near | Far | Shape | Normal | Motion |
|---|---|---|---|---|---|
| dev1 | 19.15% | 19.43% | 16.46% | 18.24% | 18.78% |
| fresh1 | 15.84% | 20.64% | 15.31% | 21.20% | 17.35% |
| blind1 | 19.28% | 16.32% | 18.24% | 16.40% | 19.19% |

## Hard gates

Each oracle passed the import, prefix, schema, finiteness, surface and blade bounds and all six physical extrema checks on every frame. The hard limits are binary invariants. Floating-point roundoff at zero is explicitly allowed.

| Run | Projection min ≥ .35 | Gap min ≥ −1e−7 | Gap max ≤ 6 | Step max ≤ 4 | At contact max ≤ 1.04 | Clear hover min > .5 |
|---|---|---|---|---|---|---|
| dev1 | 0.744828 | -1.93922e-14 | 3.42888 | 2.60533 | 0.370569 | 1.30183 |
| fresh1 | 0.736738 | -2.6279e-14 | 3.28958 | 2.66112 | 0.356804 | 1.37038 |
| blind1 | 0.739183 | -1.98543e-14 | 3.26202 | 2.63587 | 0.417954 | 1.28589 |
| nop | 1 | -7.10543e-15 | 6.72187 | 0 | 5.94328 | -7.10543e-15 |
| standalone_bypass | 1 | -7.10543e-15 | 6.72187 | 0 | 5.94328 | -7.10543e-15 |
| decoupled_or_static | 0.74124 | -2.04766e-14 | 5 | 2.67933 | 5 | 0.119034 |
| strong_competent_baseline | 0.743552 | -2.48046e-14 | 3.47675 | 2.61062 | 0.520846 | 1.20152 |

## Mechanical controls

The untouched starter fits a constant depth. The bypass installs and exercises a separate plane and quadratic knife estimator while leaving the integrated pipeline untouched. The static control fits robust local curvature and blade shape but places each frame independently with calibrated triangle targets. The strong control uses six robust iterations on both tissue and nonlinear blade basis, temporal polynomial and Gaussian smoothing, gauge interpolation, exhaustive two-branch ray search at 0.025 mm spacing, a robust log penalty on all available distances, median-filtered stereo bias and adaptive fusion. It satisfies the safety gates. Its failure is quantitative.


| Control | Reward | Near | Far | Shape | Normal | Motion | Pooled misses | Regimes ≥2 misses |
|---|---|---|---|---|---|---|---|---|
| nop | 0.0 | 1.614225 | 1.346022 | 3.884337 | 26.436439 | 0.972749 | 5 | 12 |
| standalone_bypass | 0.0 | 1.614225 | 1.346022 | 3.884337 | 26.436439 | 0.972749 | 5 | 12 |
| decoupled_or_static | 0.0 | 1.691763 | 0.314094 | 0.090671 | 1.077770 | 0.955034 | 5 | 12 |
| strong_competent_baseline | 0.0 | 0.095107 | 0.095296 | 0.059598 | 0.881757 | 0.078379 | 5 | 9 |

### Strong control by regime

| Regime | Near | Far | Shape | Normal | Motion | Missed limits |
|---|---|---|---|---|---|---|
| Mixed | 0.093542 | 0.080129 | 0.058432 | 0.891393 | 0.070747 | Normal |
| Steep tissue | 0.074526 | 0.074971 | 0.057944 | 0.732706 | 0.065676 | Normal |
| Bending patch | 0.102910 | 0.098782 | 0.055052 | 0.866399 | 0.077537 | Near, Far, Normal, Motion |
| Stereo dropout | 0.096819 | 0.116058 | 0.070815 | 0.949735 | 0.098273 | Far, Shape, Normal, Motion |
| Spatial mismatch | 0.079266 | 0.087634 | 0.063413 | 1.069054 | 0.068450 | Shape, Normal |
| Noisy ranges | 0.108677 | 0.099766 | 0.057629 | 0.812924 | 0.082445 | Near, Far, Normal, Motion |
| Gauge drift | 0.090955 | 0.087818 | 0.051177 | 0.827675 | 0.074661 | Normal |
| False matches | 0.104437 | 0.083290 | 0.057471 | 0.847655 | 0.071158 | Near, Normal |
| Tool drift | 0.092671 | 0.102357 | 0.061528 | 0.918134 | 0.076460 | Far, Normal |
| Rapid release | 0.103761 | 0.090817 | 0.061653 | 0.807310 | 0.088939 | Near, Far, Normal, Motion |
| Sustained outage | 0.098252 | 0.113204 | 0.054048 | 0.881851 | 0.077616 | Far, Normal, Motion |
| Combined | 0.095475 | 0.108724 | 0.066016 | 0.976251 | 0.088592 | Far, Shape, Normal, Motion |
