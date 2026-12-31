# Role A engineering report

## System and evidence

One CPU-only task with 12 acquisition and tissue regimes of 112 subjects each. The verifier synthesizes registered reference slices, evolves heterogeneous growth with clamped plane-strain mechanics, and withholds the last scan. Each simulated subject has two possible mechanical explanations. The inferred properties must explain both the visible fraction and aliased displacement histories. Neither future images nor hidden field realizations are passed to the estimator.

PROVENANCE.md maps the paper to the pinned code and distinguishes the adaptations from the reported animal study. audit.py confirms seven upstream methods with matching syntax trees. The Piola kernel is compiled from the upstream expression and evaluated on the nonlinear branch. VectorTD retrieves time-specific mechanical states. The upstream alternating solve is ported to a reduced Galerkin space on 98 triangles. The transport module is incomplete in the starter. Its solution uses sparse assembly and the verifier independently assembles dense weak forms in a separate process with hash-checked starter modules. Both estimated trajectories must agree with replay to 1e-7 even when the branch has zero posterior weight. The private energy derivative discrepancy was below 7e-17 and the uniform reaction check gave 0.325 under both branches.

The reference fits two coupled growth models to cumulative scans. It estimates 16 tissue and trend scores together with 22 scanner nuisance amplitudes. Wide phase periods establish an initial fit. Subsequent refinements use wrapped residuals, a random intercept for damaged patches, within-patch contrasts and a regularized curvature correction for model averaging. This is a deterministic preclinical phantom benchmark. It does not reproduce the full resolution study, provide validated patient forecasts or establish a frontier-model pass rate.

## Dual locks

F, U, S, E, R denote fraction, displacement, Piola tensor, log stiffness and the joint terminal log rates. Error headroom is 100 × (limit − measured) / limit. Worst is the largest regime mean on each axis. Values below are rounded only for display.

| Pool | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| F | 0.01325 | 0.01075336 | 18.84% | 0.01055421 | 20.35% |
| U | 0.00214 | 0.00172401 | 19.44% | 0.00172921 | 19.20% |
| S | 0.0026 | 0.00212178 | 18.39% | 0.00213555 | 17.86% |
| E | 0.0144 | 0.01163263 | 19.22% | 0.01132451 | 21.36% |
| R | 0.181 | 0.14621852 | 19.22% | 0.14356988 | 20.68% |

| Worst | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| F | 0.0171 | 0.01387935 | 18.83% | 0.01397740 | 18.26% |
| U | 0.003 | 0.00231800 | 22.73% | 0.00239534 | 20.16% |
| S | 0.00319 | 0.00247569 | 22.39% | 0.00268203 | 15.92% |
| E | 0.0193 | 0.01495813 | 22.50% | 0.01420087 | 26.42% |
| R | 0.228 | 0.17783110 | 22.00% | 0.17867773 | 21.63% |

All five pooled margins and four of the five worst-regime margins fall inside the 15–24% target in both suites. The independent worst-regime stiffness guard has 26.42% headroom. The pooled stiffness limit is tighter. The guard reflects variation in the earlier calibration probe, whose worst stiffness error was 0.0163145. It was left frozen for independent testing.

Every subject must meet Dice ≥ 0.70 at the strict 0.25 cutoff. Minima were 0.861538 and 0.800000, respectively. Both suites had zero invalid arrays, out-of-bounds calibrations, replay discrepancies over tolerance or determinant violations. Each branch uses a clamped boundary and clipped [0,1] fractions. The physical determinant must remain in [0.60,1.45] including the small-strain branch. These are hard acceptance checks.

## Repeated ARM64 runs

The development seed was 352. A preliminary calibration probe at 20270103 motivated revised regime caps. The final independent stress seed was 20270104 with the same generator and thresholds. The private stress directory changes only the seed. Each pair gave identical printed regime scores, including all five errors and Dice. Harbor 0.28.0 loaded the task definition successfully. The private verify.sh runner uses the tagged development image and runs fresh CPU containers with networking disabled and a 3 GiB memory limit. The logs in runs/ include cgroup memory.peak and complete per-regime metrics.

| Run | Reward | Seconds | Peak GiB | Timeout factor |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 96.864 | 1.037 | 6.19× |
| dev2 | 1.0 | 99.463 | 1.053 | 6.03× |
| stress1 | 1.0 | 87.75 | 1.046 | 6.84× |
| stress2 | 1.0 | 84.23 | 1.053 | 7.12× |

## Wrong controls

| Control | Reward | Pooled errors F U S E R | Regimes failing any cap | Failing ≥2 |
|---|---:|---|---:|---:|
| nop | 0.0 | Missing calibration entry implementation | — | — |
| standalone_bypass | 0.0 | Missing calibration entry implementation | — | — |
| decoupled_or_static | 0.0 | 0.0778596 0.0255882 0.0215614 0.1846253 0.4833651 | 12 | 12 |
| strong_competent_baseline | 0.0 | 0.0159592 0.0027335 0.0030008 0.0173162 0.2017710 | 9 | 5 |

The untouched workspace and a standalone log-odds forecaster leave MisfitTD unfinished. The static control runs complete mechanics and transport on the prior centers with equal model weights. The strong control uses the correct nonlinear and small-strain models, exact transport, 38-dimensional regularized joint fits, repeated numerical Jacobians, wide-to-narrow phase continuation, Huber then Cauchy weighting, and curvature-adjusted model averaging. It treats contamination pointwise. The reference estimates patch correlation. All implementations and launchers are private in a-controls/.

Strong baseline cap failures by zero-based regime are 2 (U), 3 (S), 4 (F, E), 5 (F), 6 (F, E), 7 (U, S, E, R), 8 (F, U, S), 10 (F, U, S), 11 (E).
