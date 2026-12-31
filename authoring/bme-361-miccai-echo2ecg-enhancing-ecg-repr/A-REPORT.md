# Role A engineering report

## What runs

The benchmark tests chamber geometry transfer from paired echo measurements to electrical signals. Each of 24 independent blocks has 320 calibration pairs and 512 new ECG queries with a permuted study gallery. Each query contains five simultaneous 12-lead windows sampled at 250 Hz. Mechanical observations are long-axis contours at two cardiac phases. The verifier knows the underlying triaxial cavity. Rate, electrical axis, premature beats, morphology, projection angle, signal corruption and border errors create separate sources of uncertainty. Twelve regimes each combine two independent blocks. The worker must return its ECG estimates before it sees the gallery.

The pinned code in PROVENANCE.md is on the execution path. The worker uses the original Normalisation with groups ending at 3, 6 and 12. The edited EchoViewAggregator dispatches into the original masked AttentionPooling. The independent verifier rebuilds the same matrices, pools actual view contributions again and scores the held-out correspondence with both directions of the original CLIPLoss. Its other endpoint is cosine top-one search with a continuous four-phenotype error. The fixed files have byte checks and the protected parts of the editable modules have syntax tree checks. Neither a separate executable nor a precomputed answer file is called.

The reference solves the noisy section geometry problem with robust angular regression, a directional correction and reliability logits. It estimates depolarization duration with multilead variable projection and repolarization timing with baseline-orthogonal filters. A beat consensus and within-record rate correction precede robust paired calibration. Its response variables are EDV and EF. ESV and stroke volume follow from the same pair, so independent tuning of each reported metric is impossible. This deliberately synthetic electrical association and the chamber phantom are research test fixtures. No held-out clinical performance, original encoder weights or patient data are claimed.

## Execution and reproducibility

Harbor 0.28.0 parsed the task. Docker used the requested ARM64 image and tag, network disabled, 2 CPUs, thread limits of 2, 3 GiB memory with no additional swap, and no GPU. The code uses CPU operations exclusively. No model or package downloads were needed. Dev uses seed 310572. An independent calibration check uses 96051374 (fresh). It revealed a 14.77% worst stroke-volume margin on a preliminary 3.45 mL limit. The final per-regime ceiling is 3.56 mL. A further blind suite uses 13615707 chosen after the freeze. Only the seed differs. The public smoke found a degenerate constant-target regression case, corrected with a positive floor on robust weights before the final runs.

Rebuild with the prescribed tag and run `gate.sh dev1 dev2 fresh1 fresh2 strong_competent_baseline decoupled_or_static nop standalone_bypass smoke` and `blind.sh blind1 blind2` from this directory. The evidence directory records metrics, reward and cgroup memory. The reported elapsed interval covers the verifier loop including worker startup, generation, model calls, scoring and worker shutdown. Container and verifier import startup are additional. Equal numeric results across repeats are checked for every individual regime, pooled value and maximum.

| Run | Reward | Verify loop seconds | Cgroup peak MiB | 600 s / loop |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 45.118 | 961.9 | 13.3× |
| dev2 | 1.0 | 29.951 | 963.0 | 20.0× |
| fresh1 | 1.0 | 45.341 | 963.3 | 13.2× |
| fresh2 | 1.0 | 36.016 | 963.2 | 16.7× |
| blind1 | 1.0 | 44.223 | 962.5 | 13.6× |
| blind2 | 1.0 | 57.383 | 962.4 | 10.5× |

## Acceptance margins

Each entry is the measured value followed by 100 × (limit − value) / limit. Maximum rows use the largest regime mean for that metric. All computed comparisons use the unrounded values in evidence. Discrete requirements have no slack. All six runs passed the protected code, endpoint, output dimension and dtype, finite value, exact zero padding, token ranges, chamber bounds and positivity checks. The smoke passes with the solution and reports pending implementations on the starter.

| Lock | Axis | Ceiling | Dev | Fresh | Blind |
|---|---|---:|---:|---:|---:|
| mean | Echo | 1.86 | 1.503620 (19.16%) | 1.492247 (19.77%) | 1.544438 (16.97%) |
| mean | EDV | 3.55 | 2.863508 (19.34%) | 2.941687 (17.14%) | 2.900282 (18.30%) |
| mean | EF | 1.26 | 1.012515 (19.64%) | 1.013275 (19.58%) | 1.015484 (19.41%) |
| mean | SV | 2.78 | 2.240932 (19.39%) | 2.280946 (17.95%) | 2.262014 (18.63%) |
| mean | Alignment | 4.0 | 3.215031 (19.62%) | 3.294877 (17.63%) | 3.249671 (18.76%) |
| mean | Retrieval | 0.129 | 0.103045 (20.12%) | 0.105341 (18.34%) | 0.103067 (20.10%) |
| max | Echo | 2.48 | 2.015322 (18.74%) | 1.977819 (20.25%) | 2.083562 (15.99%) |
| max | EDV | 4.22 | 3.378594 (19.94%) | 3.461543 (17.97%) | 3.506237 (16.91%) |
| max | EF | 1.47 | 1.234284 (16.04%) | 1.217101 (17.20%) | 1.162467 (20.92%) |
| max | SV | 3.56 | 2.828445 (20.55%) | 2.940593 (17.40%) | 2.816257 (20.89%) |
| max | Alignment | 4.7 | 3.914749 (16.71%) | 3.780371 (19.57%) | 3.612418 (23.14%) |
| max | Retrieval | 0.154 | 0.123423 (19.86%) | 0.119325 (22.52%) | 0.117896 (23.44%) |

## Wrong controls

The standalone attempt installs the full strong implementation in a different directory with its own wrapper. The required two upstream functions stay untouched. Both that attempt and the untouched starter stop at the unimplemented projection. The static version uses quality-only pooling and a fixed-window median waveform ridge regressor. The strong version uses angular harmonics with iteratively reweighted fitting, robust area-length correction, electrical realignment, multiscale width and derivative statistics, repolarization energy moments, rate and waveform features, leave-one-out selection of feature blocks and regularization, then robust refitting. It receives the same calibration evidence and follows the complete interface. Its errors are numerical failures of the clinical objectives. No solver identity is used in grading.

| Control | Reward | Pooled failures | Regimes over any maximum | Regimes over at least two |
|---|---:|---|---:|---:|
| nop | 0.0 | Interface failure | N/A | N/A |
| standalone_bypass | 0.0 | Interface failure | N/A | N/A |
| decoupled_or_static | 0.0 | Echo, EDV, EF, SV, Alignment, Retrieval | 12 | 12 |
| strong_competent_baseline | 0.0 | Echo, EDV, SV, Alignment, Retrieval | 7 | 5 |

| Control and lock | Echo | EDV | EF | SV | Alignment | Retrieval |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static mean | 4.453404 | 13.790624 | 7.228747 | 12.208943 | 28.755224 | 0.557728 |
| decoupled_or_static max | 5.182916 | 18.079925 | 12.565556 | 18.495134 | 61.493890 | 0.823360 |
| strong_competent_baseline mean | 1.976232 | 4.610419 | 1.165271 | 2.856037 | 4.395755 | 0.147983 |
| strong_competent_baseline max | 2.601752 | 6.270841 | 1.517448 | 3.810486 | 5.792074 | 0.193179 |

### Strong control by regime

| Shift | Echo | EDV | EF | SV | Alignment | Retrieval | Exceeded |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 Faster rate and drift | 1.561867 | 3.594415 | 1.083387 | 2.530188 | 3.130377 | 0.123346 | None |
| 1 High EMG and slower rate | 1.887267 | 5.537963 | 0.984700 | 3.231795 | 4.628836 | 0.150268 | EDV |
| 2 Lead motion bursts | 2.276116 | 6.133848 | 1.350851 | 3.810486 | 5.699152 | 0.193179 | EDV, SV, Alignment, Retrieval |
| 3 Ectopic complexes | 1.603863 | 5.422115 | 1.517448 | 2.642108 | 5.729054 | 0.156194 | EDV, EF, Alignment, Retrieval |
| 4 T inversion | 1.633152 | 3.477722 | 1.080163 | 2.411055 | 3.278769 | 0.115571 | None |
| 5 Axis dispersion | 1.767288 | 4.190033 | 1.212480 | 2.912637 | 3.893378 | 0.135624 | None |
| 6 Foreshortening | 2.601752 | 3.790836 | 1.051562 | 2.529541 | 4.224353 | 0.160665 | Echo, Retrieval |
| 7 Contour failures | 2.433720 | 3.946785 | 1.150866 | 2.639069 | 4.205018 | 0.147346 | None |
| 8 Directional dropout | 1.928055 | 3.593977 | 1.036118 | 2.395552 | 3.607178 | 0.121159 | None |
| 9 Dilated and impaired | 1.928518 | 4.659057 | 1.050671 | 2.630611 | 3.839758 | 0.139809 | EDV |
| 10 Small cavity and low EF | 2.028700 | 4.707440 | 1.174754 | 2.834099 | 4.721116 | 0.151131 | EDV, Alignment |
| 11 Mixed noise and high EF | 2.064491 | 6.270841 | 1.290255 | 3.705298 | 5.792074 | 0.181502 | EDV, SV, Alignment, Retrieval |

The strong control is a mechanical difficulty check. No frontier agent trial was run. The prefetch remains read-only and the private license accompanies the vendored excerpts. PUBLIC-HANDOFF.md inventories the public artifacts.
