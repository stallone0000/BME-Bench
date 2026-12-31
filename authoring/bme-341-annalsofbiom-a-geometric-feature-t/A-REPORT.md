# Role A engineering report

## System and grounding

The challenge estimates an atrial leaflet's material positions at mid-systole relative to a known mid-diastolic reference. A continuous chart drives independently sampled segmentation and material observations. It does not supply FE labels to the solver. The extrapolation to noisy tracking measurements is a benchmark design choice. These are kinematic tests of inference and shell mechanics, with no patient outcome claims. See PROVENANCE.md for the paper, commit and equation map.

The registered template is already fitted in MD. Only the suffix of surface_mesh_analysis/registration.py is editable. The verifier checks the prefix and shell module hashes and executes their actual source in the parent. Each first-stage estimate determines an intermediate point-set posterior with local distance decay. The engine chooses 48 segmentation samples per material vertex and sends their coordinates and ownership to the refinement hook. The worker never receives full cloud access or truth. Shell evaluation uses VTK matching topology and the original shape functions, Jacobians, local basis map, nodal tensor averaging and tangent-plane eigensystem. The adapted triangle quadrature uses one centroid because all three original quadrature sites have identical gradients. The maximum absolute difference from the original VTK implementation was 5.55e-16 over 12 meshes at independent seed 431 (compare.py). All calculations use CPU float64.

The parent constructs exact truth and prediction surfaces on the same connectivity. Projected orientation, bounded area change, nonintersection of disjoint boundary segments and first-stage material accuracy apply to **every** case. Projected area and actual 3D areal strain are different quantities. Surface fit alone cannot determine tangential motion. Excessive smoothing blunts the upper strain tail and fitting independent noisy tracks inflates spatial derivatives.

## Regimes

Each regime has ten independent draws. Every draw has 273 material vertices, 480 triangles, 16 landmark observations, 1,092 unordered candidate points and up to 1,950 independently sampled segmentation points. The cases combine annular contraction or dilation, changes of concavity, commissural shear, local tissue excursions, an anisotropic correlation peak, persistent sector ghosts, missing tracks, occlusion and clutter. The verifier shuffles cases within each suite. Values below are generator parameters, with signs preserved. Loss is outside the local dropout patch. Width, billow and twist are in mm. Focal scale and shadow radius are in material chart units.

| Regime | Width | Contraction | Billow | Twist | Focal scale | Loss | Shadow | Clutter |
|---|---|---|---|---|---|---|---|---|
| 1 | 19 | 0.04 | 2.4 | 0.5 | 0.18 | 0.375 | 0.14 | 0.07 |
| 2 | 27 | -0.12 | 3.6 | -0.5 | 0.17 | 0.405 | 0.19 | 0.05 |
| 3 | 22 | 0.13 | -1.6 | 0.6 | 0.14 | 0.345 | 0.16 | 0.09 |
| 4 | 31 | 0.17 | 2.3 | 0.3 | 0.16 | 0.435 | 0.13 | 0.12 |
| 5 | 25 | -0.09 | 4.0 | -0.4 | 0.13 | 0.375 | 0.16 | 0.07 |
| 6 | 21 | 0.09 | -2.1 | -0.6 | 0.15 | 0.435 | 0.18 | 0.07 |
| 7 | 24 | -0.03 | 1.7 | 0.9 | 0.12 | 0.375 | 0.19 | 0.09 |
| 8 | 29 | 0.15 | 2.8 | -0.8 | 0.14 | 0.345 | 0.15 | 0.12 |
| 9 | 20 | -0.15 | 2.2 | 0.5 | 0.16 | 0.465 | 0.14 | 0.06 |
| 10 | 28 | 0.08 | -0.9 | 0.7 | 0.13 | 0.395 | 0.21 | 0.1 |
| 11 | 23 | -0.1 | 3.3 | -0.7 | 0.12 | 0.395 | 0.14 | 0.09 |
| 12 | 26 | 0.12 | 1.3 | -0.9 | 0.15 | 0.445 | 0.18 | 0.11 |

## Inference and calibration

The oracle uses separate spatial covariance models for tangential motion and height. It resolves the sign and size of a coherent echo shift from measurement uncertainties and landmarks. Exclusive direct/secondary assignments include a missing-primary state. Repeated regularized solves combine soft correspondence precision, anchors and local robust quadratic surface constraints. The pressure to localize accurately competes with the need for spatially smooth derivatives.

During prototyping the candidate shuffle was corrected to permute whole 3D points. No scores from component-wise shuffling are used here. The reference code was then fixed before independent testing. Seed 9315743 prompted adjustments to guardrails for worst-group strain and seed 2460931 prompted adjustments to high-tension and projected-area limits. Both passed before those adjustments. The holdout was generated only after the final contract freeze. All three reported suites use the same generator, case count, code and published gates. Only the RNG seed changes.

Headroom is 100 × (1 − measured / ceiling). Worst means the maximum of the twelve group averages. Compression is 1 minus the smallest signed projected ratio. Upper ratio is the largest such ratio. The first five rows are the binding pooled targets.

| Axis | Ceiling | Dev | Margin | Stress | Margin | Holdout | Margin |
|---|---|---|---|---|---|---|---|
| Pooled Motion mm | 0.059 | 0.0477473 | 19.07% | 0.0482683 | 18.19% | 0.0480709 | 18.52% |
| Pooled Normal mm | 0.0148 | 0.0119125 | 19.51% | 0.0119416 | 19.31% | 0.0119790 | 19.06% |
| Pooled Area | 0.0195 | 0.0157255 | 19.36% | 0.0158122 | 18.91% | 0.0158638 | 18.65% |
| Pooled Principal | 0.0155 | 0.0124722 | 19.53% | 0.0128456 | 17.13% | 0.0125403 | 19.09% |
| Pooled Hot | 0.0231 | 0.0178550 | 22.71% | 0.0193681 | 16.16% | 0.0182550 | 20.97% |
| Worst Motion mm | 0.064 | 0.0509461 | 20.40% | 0.0521744 | 18.48% | 0.0507192 | 20.75% |
| Worst Normal mm | 0.0166 | 0.0134854 | 18.76% | 0.0134567 | 18.94% | 0.0129425 | 22.03% |
| Worst Area | 0.02425 | 0.0185574 | 23.47% | 0.0192503 | 20.62% | 0.0196649 | 18.91% |
| Worst Principal | 0.02075 | 0.0158243 | 23.74% | 0.0162357 | 21.76% | 0.0173278 | 16.49% |
| Worst Hot | 0.033 | 0.0251524 | 23.78% | 0.0280254 | 15.07% | 0.0292893 | 11.24% |
| Initial mm | 0.112 | 0.0895848 | 20.01% | 0.0866080 | 22.67% | 0.0833290 | 25.60% |
| Compression | 0.5 | 0.3811512 | 23.77% | 0.4170180 | 16.60% | 0.4198085 | 16.04% |
| Upper ratio | 1.8 | 1.4090441 | 21.72% | 1.5155726 | 15.80% | 1.5622338 | 13.21% |

Each run passed 120/120 case checks, 60/60 regime error limits and 5/5 pooled limits. Every returned field passed shape and finite-range checks. All projected boundaries were simple. Discrete criteria have no fractional slack.

## Mechanical verification

The exact development tag was built from the public environment. The private check script uses automatic removal, two CPUs, the four required two-thread environment settings, a 3 GiB cgroup memory cap and no networking. The isolated numerical worker uses single-threaded BLAS. Each run starts from a fresh image container, applies the solution, runs the interface check and invokes tests/test.sh. Time is measured inside verify.py and includes all cases, excluding interpreter and library startup. RSS is the conservative sum of parent and child maximum resident sizes, not a cgroup peak measurement. Matching results.json files were compared byte-for-byte per seed.

| Suite | Seed | Private log directory | Reward | Seconds | Peak RSS MiB | 600 s ratio |
|---|---|---|---|---|---|---|
| Dev | 67091 | oracle-dev-final | 1.0 | 34.94 | 290.2 | 17.2× |
| Dev | 67091 | oracle-dev-confirm | 1.0 | 43.12 | 290.9 | 13.9× |
| Stress | 2460931 | oracle-stress-lock1 | 1.0 | 41.32 | 295.6 | 14.5× |
| Stress | 2460931 | oracle-stress-lock2 | 1.0 | 46.14 | 295.6 | 13.0× |
| Holdout | 71824063 | oracle-holdout-lock1 | 1.0 | 39.45 | 293.1 | 15.2× |
| Holdout | 71824063 | oracle-holdout-lock2 | 1.0 | 39.41 | 292.8 | 15.2× |

* Dev results SHA-256 `81f28ca97b4843c711c89d6a2c1456ae7f0c333d6e23e4029b9cb4d9bca76407`
* Stress results SHA-256 `5654728f82f4f18d7ca6b3137c11000e87592e878bcd882edc1c20b6d9549013`
* Holdout results SHA-256 `6db63f1552f5b43714cb60047d11ea744de1afeccb7ed7875e3e7334962dec40`

## Negative controls

All controls are executable scripts in a-controls. The per-axis counts below ignore independent physical failures. Multi means groups failing two or more published regime ceilings.

| Control | Motion mm | Normal mm | Area | Principal | Hot | Missed pooled | Reward |
|---|---|---|---|---|---|---|---|
| nop | 3.5257613 | 2.5969315 | 0.1482788 | 0.1051861 | 0.1979446 | 5 | 0.0 |
| standalone_bypass | 3.5257613 | 2.5969315 | 0.1482788 | 0.1051861 | 0.1979446 | 5 | 0.0 |
| decoupled_or_static | 0.2307449 | 0.0637815 | 0.0393095 | 0.0300466 | 0.0390047 | 5 | 0.0 |
| strong_competent_baseline | 0.1791266 | 0.0126354 | 0.0349777 | 0.0259375 | 0.0339780 | 4 | 0.0 |
| sector_aware | 0.0632522 | 0.0159642 | 0.0226364 | 0.0179282 | 0.0243159 | 5 | 0.0 |

| Group failures | Motion mm | Normal mm | Area | Principal | Hot | Multi | Unsafe groups |
|---|---|---|---|---|---|---|---|
| nop | 12 | 12 | 12 | 12 | 12 | 12 | 12 |
| standalone_bypass | 12 | 12 | 12 | 12 | 12 | 12 | 12 |
| decoupled_or_static | 12 | 12 | 12 | 11 | 8 | 12 | 12 |
| strong_competent_baseline | 12 | 0 | 12 | 9 | 7 | 12 | 12 |
| sector_aware | 3 | 2 | 5 | 3 | 0 | 5 | 0 |

* The untouched starter returns MD. The standalone thin-plate fit and nearest-sample correction runs through its own smoke entry point, leaving the submitted module unchanged. Both yield the same scored geometry.
* The decoupled variant fits a regularized multi-scale field from anchors and covariance-aware candidate assignments without coupling the local segmentation to the fit.
* The strong baseline adds outlier-aware annealed soft assignment, separate low-rank deformation priors, anisotropic precision, local robust quadratic patch regression, posterior weighting and joint surface constraints. It resolves the visible surface but cannot disentangle coherent lateral replica offsets from tissue motion. The material and area limits alone reject it in every group.
* The additional sector-aware control explicitly infers the signed secondary offset, alternates direct and secondary assignment with multiscale kernel regression, then applies robust curvature-aware normal correction. Its physical checks pass. It misses the pooled limits even though the echo artifact is modeled.

No frontier agent trial was run. These controls demonstrate numerical discrimination, not a measured model pass probability. The shared base image and read-only prefetched material are retained.

## Independent consistency checks

The private invariants.py check applied rigid translation and rotation to four known biaxial stretch pairs, including simultaneous compression. The analytical area change and larger in-plane Green–Lagrange eigenvalue agreed with shell outputs at numerical precision. A crossed boundary was rejected. All MD and MS truth meshes on all three suites had simple projected boundaries and positive projected face orientation. MS to MD projected area ratios ranged from 0.56446 to 1.56646 across 360 reference pairs.

The contract fixes material indexing, static scanner coordinates, mm units, chart margins, return dtype, candidate interpretation and uncertainty, the local sample interface, unweighted tensor aggregation, sign, hot-region cardinality and ties, group weighting and inclusive thresholds. All tests run offline. The solver has no input file handling responsibility. No patient meshes, hidden scores or generator parameters are shipped inside the workspace.

## Margin interpretation

All five pooled errors on the untouched holdout have 18.52–20.97% margin. On dev and the stress suite the worst-group and case guardrails also fall in the 15–24% band. The additional post-freeze holdout shows more variation in three secondary checks. Its worst high-tension group has 11.24% headroom, maximum projected ratio 13.21%, and first-stage distance 25.60%. These checks all pass. The five pooled axes are the calibration targets. The thresholds were left frozen after this audit. The per-regime and per-case margins are empirical and should not be assumed constant on other random draws.
