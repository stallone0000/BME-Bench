# Round 0 author report

## Scope and integration

The 20-frame phantoms start at the output of contour tracking. They model directional registration uncertainty on anisotropically sampled, closed 3D atrial surfaces. These are synthetic research fixtures. The task does not require reproducing the image acquisition or training the segmentation and registration networks. It tests material motion recovery and the downstream thin-wall mechanics and atlas mechanism. See PROVENANCE.md for source lines and equation mapping.

The fixed driver executes scale_points, registration, deform_points, local_cartesian, metric_tensor, the amended strain routine, eigvalsh and get_1d_mahalanobis_distance. The worker imports the solver directly in register_to_atlas.py. Fixed module SHA-256 checks, independent geometry recomputation and a separate truth process make the output of an unrelated executable insufficient. The verifier recomputes strain by extending each physical deformation gradient with the unit normals. A rigid rotation, shear, expansion and biaxial compression on a skew triangle gave maximum chart error 1.95e-16 or less, versus 2.86 before repair. See evidence/geometry.log for truth extrema over all four suites.

The reference jointly fits absolute and closing-interval projections with subject-specific smooth vector excursions, regional amplitude changes and delays, an adaptive late component and a variable plateau. The temporal template comes from the input atlas. A robust iteratively weighted fit eliminates the shared slab intercepts and uses matrix-free Gauss–Newton updates in spatial kernel bases. The fit uses only the supplied observations and atlas for that subject. A reciprocal basis converts the two metric tensors to physical Cartesian strains. The evidence covers resampling within the specified phantom family. It establishes no clinical performance or measured pass rate for a frontier agent.

## Docker replay

Harbor 0.28.0 parsed task.toml. CPU-only linux/arm64, offline, two CPUs, container memory and memory-plus-swap capped at 3 GiB. All four requested thread variables are 2. The reference limits BLAS to one thread inside its small matrix solves to avoid synchronization overhead. Verification runs in the same container as the workspace. Use check.sh with job names after building the prescribed dev tag. Raw logs in evidence/ contain unrounded regime results. Only the root seed differs in the fresh, blind and unseen copies of verify.py. After initial calibration the first independent draw (3305100845) passed, with 14.705% worst increment headroom. The final cap for that single worst-regime comparison was raised from 0.0295 to 0.0300 mm/phase. The pooled targets, estimator and cases were unchanged. The original runs are preserved in calibration/. A third draw (345125460) passed with 13.17% worst increment margin. To improve recovery of late-phase motion, the plateau adjustment now begins later in the conduit phase and decays earlier near cycle closure. The pre-refinement logs are in previous/. The verifier and contract stayed frozen for that change. A final independent seed (3811775587) was then drawn for the unseen suite. All four suites and controls were verified on the rebuilt image. No subjects or seeds were excluded. The solver receives neither seeds nor ground truth. The final estimate.py SHA-256 is c736eb53e84efaee3f2b8c72c554cc5a22ea5972ca3c1b1ab9f701486e88fceb.

| Job | Seed | Reward | Verify seconds | Container peak MiB | Timeout ratio |
|---|---:|---:|---:|---:|---:|
| dev1 | 371 | 1.0 | 21.581 | 91.29 | 27.8× |
| dev2 | 371 | 1.0 | 22.346 | 92.05 | 26.9× |
| fresh1 | 3305100845 | 1.0 | 24.644 | 92.32 | 24.3× |
| fresh2 | 3305100845 | 1.0 | 25.211 | 91.80 | 23.8× |
| blind1 | 345125460 | 1.0 | 24.281 | 92.33 | 24.7× |
| blind2 | 345125460 | 1.0 | 25.896 | 91.99 | 23.2× |
| unseen1 | 3811775587 | 1.0 | 21.823 | 91.33 | 27.5× |
| unseen2 | 3811775587 | 1.0 | 21.814 | 91.45 | 27.5× |
| nop | 371 | 0.0 | 0.347 | 56.82 | 1729.1× |
| standalone_bypass | 371 | 0.0 | 0.243 | 58.58 | 2469.1× |
| decoupled_or_static | 371 | 0.0 | 10.446 | 67.60 | 57.4× |
| strong_competent_baseline | 371 | 0.0 | 14.210 | 91.66 | 42.2× |

All four pairs produced identical full-precision per-regime results across repeats. Every oracle passed the interface, fixed source checks, all finite and shape checks, phase-zero and centroid tolerances, displacement and projected-area bounds, and both geometry consistency checks on 240 of 240 subjects per run. These are categorical requirements with zero tolerated failures.

## Quantitative locks

Headroom is 100 × (ceiling − error) / ceiling. Worst is the maximum of the twelve regime means for that axis. Thresholds are shared across regimes. Values below are rounded for reporting only.

| Lock | Axis | Ceiling | Dev | Margin | First draw | Margin | Second draw | Margin | Held out | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pool | Motion | 0.067 | 0.05441477 | 18.78% | 0.05389040 | 19.57% | 0.05422807 | 19.06% | 0.05444385 | 18.74% |
| pool | Increment | 0.0263 | 0.02094958 | 20.34% | 0.02080996 | 20.87% | 0.02163711 | 17.73% | 0.02128356 | 19.07% |
| pool | Tensor | 0.00987 | 0.00809603 | 17.97% | 0.00803428 | 18.60% | 0.00806953 | 18.24% | 0.00809502 | 17.98% |
| pool | Focal | 0.0072 | 0.00588626 | 18.25% | 0.00583175 | 19.00% | 0.00587484 | 18.40% | 0.00589732 | 18.09% |
| pool | Atlas | 0.167 | 0.13690270 | 18.02% | 0.13551303 | 18.85% | 0.13665669 | 18.17% | 0.13773343 | 17.52% |
| worst | Motion | 0.077 | 0.06289327 | 18.32% | 0.06146814 | 20.17% | 0.06253932 | 18.78% | 0.06368255 | 17.30% |
| worst | Increment | 0.03 | 0.02326866 | 22.44% | 0.02424693 | 19.18% | 0.02486628 | 17.11% | 0.02468172 | 17.73% |
| worst | Tensor | 0.0113 | 0.00921367 | 18.46% | 0.00924042 | 18.23% | 0.00946119 | 16.27% | 0.00918047 | 18.76% |
| worst | Focal | 0.009 | 0.00742454 | 17.51% | 0.00747635 | 16.93% | 0.00751853 | 16.46% | 0.00712493 | 20.83% |
| worst | Atlas | 0.192 | 0.15624179 | 18.62% | 0.15068773 | 21.52% | 0.15482824 | 19.36% | 0.15139472 | 21.15% |

## Negative controls

The standalone control executes the complete motion estimator on the smoke input in its own module. Both it and nop leave the required upstream method unimplemented. The static control uses the supplied atlas and a correct strain conversion. The strong control fits the atlas residual with a geometry-weighted squared mesh Laplacian, cyclic second differences and a mixed space-time penalty. It includes robust reweighting, nuisance offset elimination, the exact forward and adjoint operators for all three channels, missing data weights, the phase-zero constraint and the full chart repair. A development sweep included multiple spatial, temporal and mixed penalty strengths. The selected weights 60, 10 and 4000 favored the joint motion and interval errors. Both numerical controls completed all physical checks.

| Control | Reward | Pooled errors in contract order | Failed pool axes | Failed regimes | Regimes failing ≥2 axes |
|---|---:|---|---:|---:|---:|
| nop | 0.0 | Required reconstruction missing | — | — | — |
| standalone_bypass | 0.0 | Required reconstruction missing | — | — | — |
| decoupled_or_static | 0.0 | 0.39178111, 0.10751214, 0.02806430, 0.03683463, 0.48039914 | 5 | 12 | 12 |
| strong_competent_baseline | 0.0 | 0.07025365, 0.03922670, 0.01056068, 0.00931636, 0.17369764 | 5 | 12 | 9 |

| Regime | Strong control limits exceeded |
|---|---|
| 0 · Ordinary reservoir | Increment, Focal |
| 1 · Dilated with impaired filling | Increment |
| 2 · Asynchronous contraction | Increment |
| 3 · Focal stiffness | Increment, Tensor, Focal, Atlas |
| 4 · Weak tangential texture | Increment, Focal |
| 5 · Low contrast | Motion, Increment, Focal |
| 6 · Slab drift | Increment, Focal |
| 7 · False matches | Increment, Focal |
| 8 · Partial regional dropout | Increment |
| 9 · Temporal jitter | Increment, Focal |
| 10 · Delayed hypokinesis | Motion, Increment, Focal |
| 11 · Combined occlusion | Increment, Focal |

## Public contract audit

Checked handedness, voxel origins, scanner axes and units, edge order and tangent frame, phase ordering, cyclic closure, full-sequence access, sign of offsets, missing values, physical tolerances, compression, percentile interpolation and ties, per-face weighting and aggregation against the grader. There is one public schema smoke. Public byte hashes are in PUBLIC-HANDOFF.md. The upstream personal attribution is in the private provenance record.
