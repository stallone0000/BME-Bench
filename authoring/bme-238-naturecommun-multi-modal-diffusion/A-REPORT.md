# Round 2 engineering and verification report

## System boundary and grounding

I read the prior B report in full before editing. This single T05_CSB task retains the CPU path of the ARM64 compbio-gpu image. The frozen source digest and license match the archive. PROVENANCE.md records the checked source revision and location of the forward corruption, observation resets, dual cross-attention and assay decoder. The task profiles reduced synthetic acquisitions with fixed projections. The control measurements, feedback, sparse cache, thresholds and assay challenges are engineering extensions. These results do not establish performance on patients or an experimental atlas.

A cell now arrives with a time-ordered series of reference differences and two concurrent monitor replicates. A hidden change of instrument setting rotates the technical factors. Shared effects couple the assays with unequal loadings. Private effects can be stronger on the less precise side. Sporadic gross readout errors contaminate all three streams. Each cell requires a fresh commitment before the biological path or projections are visible. The verifier subtracts the two estimates directly from the measured pair. Only then does it construct the paths used for planning and sparse replay. It constructs the clean dense paths separately with identical diffusion draws.

The active bodies of GaussianDiffusion.q_sample, CrossAttentionBlock_cell._forward and Decoder.decode match the upstream functions after Python syntax normalization. See r2/upstream.py and r2/results/upstream.log.

The graph budget remains exactly 192 shared edges for both attention directions, five levels and three lanes. Conditional resets, unconstrained responses, local diagonals, late intervention differences and decoded profiles inherit the calibration residual. Errors from attributing a common disturbance to one assay can cancel in the sum, so the two component errors are independently binding. Graph support and both sets of weights determine the other four metrics through all feedback steps. Regime ceilings apply before pooling can hide a weak group. The six instrument strata each include two different biological panels. The full evaluation makes 4,800 sparse calls on three lanes, in addition to interface probes.

## Oracle and controls

The oracle estimates the recent joint subspace with iteratively clipped low-rank fits and a residual-based change point. It separates modes by the spectrum of the RNA restriction, removes leakage of private factors and fits the replicated readings with noise-weighted robust regression. Its graph search uses moment matching on all lanes, shared-edge exchanges, two starts and a bounded joint refit using an adjoint through feedback. It receives no truth, hidden seed, mode counts, decoder or regime label.

The recovered submission is in a-controls/r1_winner. The eleven source edits recovered by r2/recover.py come from the trajectory recorded in HARBOR-SOL62M-R1.json. Its build script compiles the final sources unchanged. On the archived Round 1 tests it reproduces reward 1.0, 34/34 and the complete original metric summary including every cohort value. On the new service, the public zero-offset default allows its full graph optimization and sparse execution to run.

The recovered planner executed all 960 cells successfully on Round 2. It passed every structural, execution, determinism and resource check but failed all twelve numerical limits. Its pooled response error rose from approximately 0.0067 per direction in the archive to 0.16237 jointly against the drift-free target.

The strong baseline uses the same replay optimizer and executor as the oracle. It estimates the break from a robust projection distance, estimates rank from the spectrum, uses winsorization and three clipped PCA refinements, separates private and shared directions and runs twelve iterations of noise-scaled Huber regression. The static control receives oracle calibration and uses disjoint optimal bipartite matchings of time-averaged reciprocal attention. The standalone control builds a complete implementation in a separate directory and runs an example there. The required service modules remain untouched. The nop leaves the starter unchanged. An extra response-priority ablation changes only the derivative penalty during weight fitting.

## Docker measurements

All runs use the ARM64 task image, two CPU cores, no network, a 4 GiB container and the thread settings in r2/run. The verifier uses one thread per worker. Wall time adds both timed commands, including compilation, smoke, interpreter startup and verification. The resource check counts parent peak RSS plus twice the higher worker peak. Shared pages can be counted multiple times.

| Run | Reward | Checks | Wall s | Peak MiB | Failing regimes |
|---|---:|---:|---:|---:|---:|
| dev | 1.0 | 34/34 | 80.22 | 1647.5 | 0 |
| dev_repeat | 1.0 | 34/34 | 86.74 | 1647.8 | 0 |
| fresh | 1.0 | 34/34 | 79.16 | 1642.0 | 0 |
| fresh_repeat | 1.0 | 34/34 | 102.50 | 1645.3 | 0 |
| r1_winner | 0.0 | 22/34 | 218.23 | 1645.1 | 6 |
| strong_competent_baseline | 0.0 | 26/34 | 89.94 | 1646.9 | 6 |
| decoupled_or_static | 0.0 | 26/34 | 14.13 | 1651.8 | 6 |
| standalone_bypass | 0.0 | 14/34 | 7.79 | 1545.5 | API failure |
| nop | 0.0 | 14/34 | 2.90 | 1545.6 | API failure |
| response_priority | 0.0 | 32/34 | 95.10 | 1647.3 | 6 |

### Oracle margins

| Measure | Lock | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| shared | pooled | 0.00486 | 0.0039239 | 19.26% | 0.0039985 | 17.73% |
| shared | worst | 0.00655 | 0.0053253 | 18.70% | 0.0054132 | 17.36% |
| private | pooled | 0.00542 | 0.0043327 | 20.06% | 0.0043661 | 19.44% |
| private | worst | 0.0074 | 0.0058279 | 21.24% | 0.0059368 | 19.77% |
| response | pooled | 0.0126 | 0.0101991 | 19.05% | 0.0101856 | 19.16% |
| response | worst | 0.0146 | 0.0116467 | 20.23% | 0.0118919 | 18.55% |
| sensitivity | pooled | 0.0376 | 0.0304068 | 19.13% | 0.0300469 | 20.09% |
| sensitivity | worst | 0.0425 | 0.0336913 | 20.73% | 0.0351665 | 17.26% |
| conditional_contrast | pooled | 0.01645 | 0.0132897 | 19.21% | 0.0130914 | 20.42% |
| conditional_contrast | worst | 0.0185 | 0.0143215 | 22.59% | 0.0150228 | 18.80% |
| assay_error | pooled | 0.00338 | 0.0027534 | 18.54% | 0.0027326 | 19.15% |
| assay_error | worst | 0.00395 | 0.0032036 | 18.90% | 0.0031561 | 20.10% |

The 12 continuous locks have 17.26% to 22.59% margin using 100 × (1 − error/ceiling). Minimum time headroom including setup is 5.85×. Repeated runs match all 12 panel hashes and all unrounded panel and regime metrics on each seed. Each hash covers the committed offsets, W, independently reconstructed states and diagonals. The verifier also compares candidate outputs across workers on a separate probe.

### Controls on the same development acquisitions

| Measure | Winner pooled / worst | Strong pooled / worst | Static pooled / worst | Response-priority pooled / worst |
|---|---:|---:|---:|---:|
| shared | 0.109546 / 0.140625 | 0.008618 / 0.012801 | 0.003924 / 0.005325 | 0.003924 / 0.005325 |
| private | 0.114044 / 0.138974 | 0.009340 / 0.014142 | 0.004333 / 0.005828 | 0.004333 / 0.005828 |
| response | 0.162370 / 0.201763 | 0.014963 / 0.019689 | 0.920096 / 0.993884 | 0.008840 / 0.010402 |
| sensitivity | 0.062598 / 0.080523 | 0.030792 / 0.034033 | 0.837197 / 0.938761 | 0.051880 / 0.057040 |
| conditional_contrast | 0.086571 / 0.130193 | 0.014822 / 0.018244 | 0.816693 / 0.862788 | 0.008733 / 0.010221 |
| assay_error | 0.047370 / 0.054876 | 0.004259 / 0.005799 | 0.206403 / 0.219337 | 0.002390 / 0.002890 |

The response-priority run lowers pooled response error from 0.010199 to 0.008840 and contrast from 0.013290 to 0.008733. Its sensitivity error climbs from 0.030407 to 0.051880, failing both limits. With the strong calibration heuristic, sensitivity and contrast still pass both limits while drift, response and assay errors fail both. These runs isolate two different causes of failure.

The regime failures below compare individual regime means to the worst-regime ceilings. Pooled failures do not count toward the regime total.

| Regime | Strong baseline violations |
|---|---|
| balanced | shared |
| shallow_R | private |
| variable_A | private |
| shared_shift | shared, assay_error |
| private_shift | shared, private, response, assay_error |
| mixed_stress | shared, private, response, assay_error |

### Evidence and limits

The development seed is 3915302640. A separate calibration seed of 243590361 was used for setting limits. The pilot and development logs predate the release freeze and contain provisional ceilings. After freezing task bytes in r2/frozen.sha256, a random validation seed of 103652182 was drawn. The fresh test copy differs only by this seed. The draw changes the underlying assays, noise, controls, hidden projections and heads. The design and regime families remain fixed. These are finite-seed tests.

The private r2/results directories contain the actual verifier JSON, reward and shell timing logs. From the benchmark root, run r2/run via its authoring path with candidate name and output label, optionally followed by an absolute test directory. Use oracle for the reference solution. The recovery script takes the original trajectory JSON and a clean destination directory. r2/audit.py checks file hashes, anonymity, the archive, seed isolation, paired repeatability, pooled and worst results, resource margins and the control matrix. The verifier assumes cooperative in-process code. It checks input immutability and samples child counts, with no claim of sandboxing arbitrary hostile submissions.
