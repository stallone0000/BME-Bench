# Role A report

## Scope and evidence

The task reconstructs spatial single-cell multiome measurements on ARM64 CPU. The GPU-capable base runs offline with no device request or extra installations. The frozen reduced-width instrument uses synthetic, sequence-derived features. This is a benchmark extension of single-cell accessibility to expression inference. No human data, checkpoint reproduction, clinical claim, causal inference or training convergence is involved. The provenance record maps the exact operators.

Each suite comprises 12 regimes × 8 independently generated atlases × 160 fields, giving 15,360 fields, 552,960 anchor cells and 46,080 unknown RNA transforms. Each field has three partially overlapping targeted RNA rounds. The hidden observation model varies tissue domain scale, isolated cells, anisotropy, ambient mixing, feature bias, shared depth and local loss. Regimes 0–11 respectively emphasize baseline sparsity, weak chromatin with deep RNA, weak RNA, infiltration, elongated domains with strong gain variation, background contamination, contiguous capture failure, strong shared depth variability, fragmented domains under gain variation, weak shared depth, mixed interference and small domains with washout.

The calibrated upstream instrument constructs state-specific transcript compositions on both sides of the test. The scorer loads only hash-checked source for the hidden forward model. The candidate runs in a separate Python process, receiving numeric arrays without labels. It must implement the new method inside the real encoder. A hook checks the ordered full-atlas input and an exact replay of the frozen model output. Both radial expansion and log-distance decay, a full peak layer, four directional cross-attentions in two residual blocks and the positive count head execute. See verified/audit.log for the observed calls, coordinate round trips for all 72 codes and distance checks. This checks execution and interface integrity. It cannot prove arbitrary submitted code uses every intermediate value.

The reference alternates feature-response calibration and count likelihood estimation. It compares all six view pairs, including overlap beyond the anchor, combining local state evidence, spatial context and shared depth. It marginalizes a 72³ joint pose distribution separately for each field. Weighted registered likelihoods feed a spatial model with an independent mobile-cell component. Cavity messages give both state marginals and edge disagreement probabilities. These compete on boundary misses versus spurious cuts and on local recovery versus aggregate expression. No fitted weights, oracle-only inputs or inverse copies of the phantom are used.

## Acceptance evidence

Headroom is 100 × (ceiling − score) / ceiling. The worst column uses the maximum regime score on each axis. A hard invariant admits zero violations. Error values in the report reproduce logged precision. The grader compares unrounded values.

| Lock | Axis | Ceiling | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| avg | Frame error | 0.21 | 0.16953125 | 19.27% | 0.16742622 | 20.27% |
| avg | Sparse state | 0.65 | 0.52433870 | 19.33% | 0.52561313 | 19.14% |
| avg | Expression RMS | 1.218 | 0.97859938 | 19.66% | 0.98300392 | 19.29% |
| avg | Miss | 0.144 | 0.11519520 | 20.00% | 0.11536054 | 19.89% |
| avg | False edge | 0.278 | 0.22276362 | 19.87% | 0.22326342 | 19.69% |
| max | Frame error | 0.3 | 0.23203125 | 22.66% | 0.23072917 | 23.09% |
| max | Sparse state | 0.8 | 0.64714771 | 19.11% | 0.62184492 | 22.27% |
| max | Expression RMS | 1.38 | 1.13747590 | 17.57% | 1.09085711 | 20.95% |
| max | Miss | 0.165 | 0.13152661 | 20.29% | 0.13056288 | 20.87% |
| max | False edge | 0.335 | 0.27156286 | 18.94% | 0.25731935 | 23.19% |

All 96 batches per run must satisfy shape, finite values, unit simplex within 1e-5, exact exterior zeros, valid integer transforms and frozen forward replay. Both suites had zero violations. The pooled and single-regime ceilings apply simultaneously. The first four-atlas pilot exposed excessive variability in the worst frame rate. The final design doubles the independent atlases per regime. The fresh seed was run after freezing that change and the score limits.

| Suite | Seed | Run | Score | Seconds | Cgroup GiB |
|---|---:|---:|---:|---:|---:|
| dev | 475631 | 1 | 1.0 | 48.23 | 0.858 |
| dev | 475631 | 2 | 1.0 | 67.326 | 0.872 |
| blind | 39182567 | 1 | 1.0 | 49.231 | 0.848 |
| blind | 39182567 | 2 | 1.0 | 63.285 | 0.849 |

Both runs agree on all 12 logged regime rows and both summaries in each suite. The 600 s timeout is 8.9× the slowest measured suite evaluation. Timings include worker startup, phantom creation, inference, scoring and shutdown. The initial grader interpreter import and shell startup are outside this timer. The cgroup high-water mark includes both processes. No GPU memory is used.

## Mechanical controls

| Control | Frame | Sparse state | Expression | Miss | False edge | Reward |
|---|---:|---:|---:|---:|---:|---:|
| nop | — | — | — | — | — | 0.0 |
| standalone_bypass | — | — | — | — | — | 0.0 |
| linked_bypass | — | — | — | — | — | 0.0 |
| decoupled_or_static | 0.98556858 | 0.91452418 | 1.73721512 | 0.00436679 | 0.86278830 | 0.0 |
| strong_competent_baseline | 0.30837674 | 0.67302476 | 1.08226601 | 0.17571590 | 0.22471882 | 0.0 |

The untouched method and standalone predictor leave the required extension unimplemented. A further wired predictor returns valid arrays without invoking the instrument and is rejected by the forward hook. The static solver uses a calibrated ATAC posterior and neighboring marginal disagreements. The strong solver corrects ambient and shrinks per-feature response estimates. It computes normalized multinomial likelihoods, iterates spatial smoothing, scans all 72 frame codes with a log-overlap and depth score, then performs two alternating re-registration sweeps against the other three aligned channels before fusion and edge estimation. Its pooled frame, sparse-state and boundary miss errors exceed their limits.

| Regime | Frame | Sparse state | Expression | Miss | False edge | Failed local limits |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.27187500 | 0.66958590 | 0.99082410 | 0.17142190 | 0.21807770 | Miss |
| 1 | 0.29947920 | 0.61084270 | 1.03295300 | 0.18048230 | 0.19615730 | Miss |
| 2 | 0.33541670 | 0.62022860 | 1.14756480 | 0.17912260 | 0.21728920 | Frame error, Miss |
| 3 | 0.32734380 | 0.75479480 | 1.00107020 | 0.17205830 | 0.25080720 | Frame error, Miss |
| 4 | 0.30546880 | 0.63881080 | 1.20785300 | 0.17819530 | 0.21884780 | Frame error, Miss |
| 5 | 0.29661460 | 0.68494110 | 1.08624150 | 0.17565130 | 0.22430700 | Miss |
| 6 | 0.37994790 | 0.68336090 | 1.17413360 | 0.18354150 | 0.23063470 | Frame error, Miss |
| 7 | 0.22447920 | 0.65853800 | 1.09675010 | 0.17051880 | 0.22651680 | Miss |
| 8 | 0.34114580 | 0.75884500 | 1.06885770 | 0.17161480 | 0.25389630 | Frame error, Miss |
| 9 | 0.28723960 | 0.59109630 | 0.95412590 | 0.17749910 | 0.18671430 | Miss |
| 10 | 0.37786460 | 0.74345230 | 1.26512350 | 0.18335610 | 0.25279190 | Frame error, Miss |
| 11 | 0.25364580 | 0.66180060 | 0.96169460 | 0.16512870 | 0.22058550 | Miss |

Two or more local limits failed together in 6 regimes (2, 3, 4, 6, 8, 10). No live frontier-agent trial was performed.

## Reproduction

Use ./run build, ./confirm dev, ./confirm blind and ./controlcheck from this directory. The ordinary suite uses tests/test.sh and its reward file. The independent suite calls the same grade.run with a fresh seed and records the boolean return. Run ./run python3 /controls/audit.py for operator and frame checks. Each invocation uses the approved image, isolated network, two cores, four thread caps, 3 GiB memory with swap disabled and automatic removal. See verified/ for raw records. The private MIT notice accompanies the authoring package and must travel with source redistribution.
