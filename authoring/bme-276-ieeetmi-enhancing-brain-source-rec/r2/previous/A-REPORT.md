# Role A verification report for Round 1

**Decision** — Ready for independent Role B review. This single T07_NRE neuro-signal task evaluates a CPU-only, offline EEG inverse on synthetic observations from two anatomical BEM geometries. The prior Role B and C reviews refer to Round 0. No new Harbor solver trial is claimed here.

## What changed

The earlier winner inverted the nominal image, fitted a robust multiscale patch model and estimated one gain vector and one conductivity mix over independent events. A single calibration now conflates two instrumentation states. Reference voltage enters before amplification and shares the uncertain gain vector. Cable pickup enters after amplification with a separate signed spatial pattern. Both coherent disturbances have fresh random coefficients on every response. The change affects both the pattern and the gain vector at one unmarked boundary. The background noise profile stays fixed. The solver sees neither the boundary nor the shared parameters. Sensor dropout, contact transients, shifted source extent and conductivity uncertainty remain.

The input path, method signatures and immutable starter regions are unchanged. The private numerical assets retain 599 and 531 active sites on 14 mm lattices and two conductivity solutions per head. The upstream checkout at 4545f5f50ab4e74ed6a87ea297cb952b88c0aead supplied the lead fields, block eLORETA inverse, volume masking and attention primitive. A fresh Docker extraction from the checkout matched all six arrays exactly. See r1/final/provenance.log, PROVENANCE.md and extract.py. The acquisition stressors and acceptance levels are benchmark choices. There are no patient data or clinical performance claims.

## Reference implementation

The conditioning stage recovers the sensor coordinates from the image and projects normalized masked three-dimensional patches through both endpoint fields. The spatial stage uses neural field covariance to find pickup in contrasts with low expected neural power. It compares endpoint modes to locate the discontinuity. Within each segment, it estimates an interference subspace and uses robust conditional sensor residuals to screen local faults. A multiscale search fits three moment components plus two nuisance amplitudes. It profiles out these local parameters before updating channel gain, cable loading and conductivity with gauge constraints. Each segment obtains its own estimate of the fixed conductivity. A learned width prior and QKVAttention pool candidate signed maps before the fixed volume gather.

Suppressing coherent interference risks removing neural signal. Narrowing the spatial estimate can improve peak strength while increasing transport and current error. Strong residual fitting can absorb contact artifacts and rotate the inferred moments. Direction preserves sign and the clean-field score excludes gain and interference. Each endpoint has an independent pooled limit stricter than the mean of its four regime limits. Both locks use the same physical units and unrounded errors. The recording is available offline. The resource constraint is enforced by the worker and grader timeouts, peak RSS check and container limits.

## Docker evidence

The image is `bmebench-a-bme-276-ieeetmi-enhancing-brain-source-rec:r1` on linux/arm64. The private runner uses automatic removal, two CPUs, four 2-thread settings, no network, a 4 GiB container and an exit cleanup trap. The verifier checks both submitted suffixes and fixed prefixes, the isolated two-file import, pipeline calls and pass-throughs, CPU finite tensors, gathered map norms, the first recording repeated after the other seven, and peak memory. Each suite scores 5,120 events and repeats 640 for determinism. All four solution runs returned 1.0 with 20/20 checks and zero repeat difference. Both runs of each seed matched exactly at the session metric level.

| Suite | Grader s | Worker s | Combined peak MiB | Smallest time factor | Margin range % |
|---|---:|---:|---:|---:|---:|
| dev1 | 53.196 | 50.5559 | 1619.43 | 10.09× | 16.76–20.88 |
| dev2 | 76.401 | 72.8461 | 1647.8 | 7.00× | 16.76–20.88 |
| validation1 | 79.979 | 75.2551 | 1646.91 | 6.78× | 15.33–23.44 |
| validation2 | 61.059 | 58.2422 | 1631.82 | 8.76× | 15.33–23.44 |

Time factor is the smaller of 510 s divided by worker time and 560 s divided by grader time. The outer verifier has 600 s. Peak RSS has a 3072 MiB ceiling. Scores and margins below follow current, direction, transport in mm, peak and field order. Margins are 100 × (1 − score / limit).

| Suite | Scope | Errors | Margins % |
|---|---|---|---|
| dev1 | reference | 0.251484 / 0.040519 / 2.121351 / 0.267954 / 0.056741 | 20.06 / 17.14 / 20.49 / 19.24 / 19.96 |
| dev1 | pickup | 0.256615 / 0.046053 / 2.332365 / 0.254267 / 0.068239 | 19.86 / 19.57 / 20.21 / 19.59 / 19.41 |
| dev1 | contact | 0.273302 / 0.045291 / 2.255041 / 0.274189 / 0.066248 | 19.14 / 19.35 / 18.59 / 19.73 / 18.98 |
| dev1 | sparse | 0.357040 / 0.061129 / 3.530660 / 0.297079 / 0.094120 | 19.53 / 20.88 / 19.30 / 20.84 / 18.51 |
| dev1 | pooled | 0.284610 / 0.048248 / 2.559854 / 0.273372 / 0.071337 | 17.26 / 17.67 / 17.29 / 17.53 / 16.76 |
| validation1 | reference | 0.259234 / 0.040101 / 2.258977 / 0.255303 / 0.059616 | 17.60 / 17.99 / 15.33 / 23.06 / 15.90 |
| validation1 | pickup | 0.250732 / 0.045802 / 2.266649 / 0.242071 / 0.065617 | 21.70 / 20.01 / 22.45 / 23.44 / 22.50 |
| validation1 | contact | 0.276259 / 0.047128 / 2.271632 / 0.274884 / 0.067691 | 18.27 / 16.08 / 17.99 / 19.53 / 17.22 |
| validation1 | sparse | 0.358378 / 0.061311 / 3.530044 / 0.299104 / 0.093875 | 19.23 / 20.64 / 19.31 / 20.30 / 18.72 |
| validation1 | pooled | 0.286151 / 0.048585 / 2.581826 / 0.267841 / 0.071700 | 16.82 / 17.09 / 16.58 / 19.20 / 16.34 |

Development master 219113507 and final validation master 795457512 use identical tests except for the random draw. The first validation draw became calibration data after exposing a 26.33% margin. The revised threshold was frozen before drawing the final validation seed. See CALIBRATION.md for the complete sequence.

## Discrimination

| Control | Reward | Failed regimes | Failed pooled axes | Pooled errors | Grader s |
|---|---:|---:|---:|---|---:|
| r0_winner | 0.0 | 4 | 5 | 1.268547 / 0.645067 / 18.960202 / 0.439163 / 0.825257 | 151.08 |
| strong_competent_baseline | 0.0 | 4 | 5 | 0.589533 / 0.281457 / 7.063103 / 0.357945 / 0.450876 | 58.683 |
| joint_pca | 0.0 | 4 | 4 | 0.472704 / 0.192415 / 5.359663 / 0.329282 / 0.290746 | 82.161 |
| decoupled_or_static | 0.0 | 4 | 5 | 1.435533 / 0.605726 / 17.956697 / 0.814963 / 0.748491 | 77.685 |
| standalone_bypass | 0.0 | 0 | 0 | 0.284610 / 0.048248 / 2.559854 / 0.273372 / 0.071337 | 64.886 |
| nop | 0.0 | — | — | — | 0.0 |

* `r0_winner` replays all recorded module edits against the archived starters. The original job stored a trajectory, so the final files were reconstructed from its commands. The listing at index 57 matches. With the same two SHA-256 digests as the Round 1 replay, both passes over the first archived session reproduced all five recorded metrics at full precision. The archived job scored 1.0 across its full suite. In Round 1 the replay passed integrity, repeat, bounds and resource checks but failed every metric in each regime and pooled. See r1/checkwinner, r1/replay.log, r1/positive and r1/harbor-r0.json.
* `strong_competent_baseline` estimates the switch from the contrasting endpoint modes and a PCA loading per segment. It fits reference and cable amplitudes jointly with three signed moments, robustly rejects contacts, refines gain and conductivity, learns a width prior and pools spatial hypotheses. Fixing the independently estimated interference pattern retains neural leakage. It fails multiple axes in every regime.
* `joint_pca` goes further and updates the pickup loading and gains together using robust posterior-weighted two-regressor corrections. It retains the ordinary PCA initialization and estimates the electrode corrections without profiling five local coefficients. This early oracle candidate provides a second coupled baseline.
* `decoupled_or_static` uses the prior author solution with a norm guard. It retains robust gain and conductivity calibration and multiscale attention, treating all events as one instrumental state.
* `standalone_bypass` runs the full reference reconstruction behind a raw volume and noise pass-through. Its numerical scores match the reference. Only the two-stage check rejects it.
* `nop` retains both starters and fails the two static checks.

| Regime | Replayed winner errors | Strong baseline errors |
|---|---|---|
| reference | 1.364084 / 0.750133 / 20.684220 / 0.448221 / 0.928004 | 0.945054 / 0.605703 / 13.716115 / 0.445115 / 1.099492 |
| pickup | 1.159715 / 0.517931 / 16.752964 / 0.453083 / 0.720845 | 0.355293 / 0.113807 / 3.404506 / 0.289477 / 0.154921 |
| contact | 1.263473 / 0.632595 / 18.993055 / 0.415756 / 0.822005 | 0.523777 / 0.212455 / 5.485667 / 0.353969 / 0.284248 |
| sparse | 1.286917 / 0.679610 / 19.410570 / 0.439592 / 0.830174 | 0.534008 / 0.193865 / 5.646124 / 0.343216 / 0.264844 |

## Handoff and limitations

See r1/README.md for reproduction, r1/final/ for Docker receipts and r1/evidence.py for the mechanical checks. PUBLIC-HANDOFF.md lists only public hashes and the blind handoff scope. The starter smoke checks tensor shape and finiteness only. The anonymous build context contains no assets or solution. Private tests preserve the required notices. The Round 1 verifier adapts the earlier grader and is provided for independent review. Results demonstrate finite-seed discrimination and reproducibility on the supplied anatomy. The interface checks cover plain pass-throughs and call wiring and do not establish arbitrary semantic use of intermediate features.
