
# Round 0 engineering report

## Scope and grounding

The independently evaluated core is event-related BOLD estimation followed by structural and contextual neural decoding. The supplied 2024 preprint and the repository's 2025 journal record differ in title and authorship. PROVENANCE.md ties the exact preprint sections to the verified commit and records all adaptations. No natural-image generator, pretrained weights, NSD downloads or GPU are needed. The scores measure propagation of acquisition error through a reduced calibrated decoder, with no claim of clinical validation or reproduction of the journal's image results.

The verifier calls the edited preparation and regression modules on every subject. Stimulus grouping from the original data preparation path directly controls the localizer matrix. Its standardized beta outputs feed the two-layer bidirectional recurrent decoder and the raw per-token linear regressors. The verifier executes checked fixed source in its own process for both clean and recovered inputs. The independent parity check (parity.py, parity.log) found exact CPU equality for recurrent forward propagation with identical weights, localizer normalization and repeated-stimulus averaging. The worker receives observations over a pipe and returns only the response and beta matrices. Neither a sidecar executable nor modified readout weights can substitute for the scored path.

## Phantom and inverse problem

The independent check_phantom.py audit verified frame windows, signed anchor indexing, complete event permutations, parcel and localizer counts, finiteness, true physical bounds and 520 distinct beta targets across both seeds. See phantom-audit.log.

Each verification uses 260 independently drawn subjects, 780 scanner runs, 40 unknown stimuli and 16 calibrated anchors per run, 96 permuted voxels in four parcels and an independent 320-stimulus localizer. The phantom draws early and higher visual preferences from common latent scene drives plus individual voxel variability. It convolves signed activation impulses with run- and parcel-specific vascular responses, then adds polynomial drift, correlated Gaussian noise, physiological mixtures and intermittent motion. Nuisance loadings partly overlap the response subspace. The two feature errors measure structural distortion and centered contextual direction, separately from vascular calibration, activation amplitude and tail loss.

The reference infers shared dimensionality from the localizer, estimates parcel nuisance time courses in the weakly responsive spatial complement and suppresses atypical frames. It fits an initial smooth response on calibration events. Recovery alternates between vascular estimation and a joint repeated-event solve with shared factors and private voxel effects. The latter are eliminated analytically before the cross-parcel solve. This balances response bias against amplified noise, preserves small voxel-specific effects and limits the worst stimulus errors. No case identifiers or hidden ground truth enter the solution.

## Blind check and calibration

Pooled and worst locks both apply. Headroom is 100 × (1 − error / ceiling). Worst means the largest of the 12 subject means for a given axis. Values below are rounded for display only. The first calibration (seed 94627391) passed but its worst response error 0.0371591 left only 10.46% against 0.0415. At a relaxed 0.0438 ceiling the second calibration (500871291) also passed, with 26.0% worst response and 14.8% worst context margins. See pilot-results/. The repeated variability in regime 11 motivated doubling that regime to 40 independent subjects while preserving equal regime weights. The extended runs used 0.0425 for response and 0.114 for context. The development response maximum came down to 0.0318974, giving 24.95% margin, so the published gate restores the original tighter 0.0415. The change affects only the post-run comparison. report.py rechecks every full-precision regime score against the published gate. No reward changes. No pooled ceilings or solver code changed during those checks.

The final development seed is 2718. The independent holdout uses 756291843, first evaluated after the revision. holdout_grade.py differs from tests/grade.py only by that seed. Both pairs agree exactly across all printed regime and aggregate rows. Raw logs are in runs/.

| Lock | Axis | Limit | Dev | Margin | Blind | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| pooled | Response | 0.034 | 0.0275819 | 18.88% | 0.0287125 | 15.55% |
| pooled | Activation | 0.126 | 0.1017883 | 19.22% | 0.1015568 | 19.40% |
| pooled | Structure | 0.18 | 0.1456163 | 19.10% | 0.1457409 | 19.03% |
| pooled | Context | 0.097 | 0.0786084 | 18.96% | 0.0773697 | 20.24% |
| pooled | Tail activation | 0.146 | 0.1177065 | 19.38% | 0.1176339 | 19.43% |
| worst | Response | 0.0415 | 0.0318974 | 23.14% | 0.0331871 | 20.03% |
| worst | Activation | 0.141 | 0.1135450 | 19.47% | 0.1153018 | 18.23% |
| worst | Structure | 0.201 | 0.1636092 | 18.60% | 0.1638948 | 18.46% |
| worst | Context | 0.114 | 0.0901303 | 20.94% | 0.0908743 | 20.29% |
| worst | Tail activation | 0.167 | 0.1339237 | 19.81% | 0.1339823 | 19.77% |


All 260 subjects per run passed the hard bounds on both suites. Zero shape, finiteness, response origin, amplitude, peak or lag violations are allowed. All four reference runs passed the integration gate. Discrete gates have no percentage slack.

## Negative controls

The untouched starter and a functioning standalone fixed-response command line both leave the required preparation entry point unimplemented. The latter also executes its own smoke input before verification. The static control integrates both modules, removes quadratic drift and solves a pooled regularized event design with one fixed impulse kernel. The strong control fits a smooth double-gamma library with continuous regularized coefficients, joint repeat regression, frame reweighting, residual physiological component extraction and localizer-derived spatial covariance shrinkage within each parcel. Its full numerical run exercises the same readouts and metrics. It does not use the joint across-parcel latent inverse.

H, A, S, C and T denote response, activation, structure, context and tail, respectively. A dash denotes no violations. Numeric scores are unavailable when the integration gate fails.

| Control | Reward | Physical | H | A | S | C | T | Failed pooled | Groups failing ≥2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | entry failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| standalone_bypass | 0.0 | entry failed | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| decoupled_or_static | 0.0 | True | 0.3583576 | 0.5600971 | 0.6742673 | 0.3767924 | 0.6770435 | HASCT | 12 |
| strong_competent_baseline | 0.0 | True | 0.0491478 | 0.1472249 | 0.2001274 | 0.0876835 | 0.1755420 | HAST | 9 |

| Regime (zero based) | Main stress | Strong H | A | S | C | T | Failed regime axes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | mixed interference | 0.044198 | 0.138181 | 0.185000 | 0.073988 | 0.172214 | HT |
| 1 | slow vascular peak | 0.039999 | 0.130504 | 0.178171 | 0.079200 | 0.157174 | – |
| 2 | rapid short-delay runs | 0.056695 | 0.152948 | 0.205348 | 0.086691 | 0.181396 | HAST |
| 3 | parcel dispersion | 0.051597 | 0.142056 | 0.192175 | 0.092484 | 0.166240 | HA |
| 4 | gain shifts | 0.040385 | 0.135713 | 0.186484 | 0.076682 | 0.158638 | – |
| 5 | dense overlap | 0.053269 | 0.159822 | 0.212172 | 0.097053 | 0.194732 | HAST |
| 6 | strong undershoot and four modes | 0.055265 | 0.139099 | 0.192769 | 0.089185 | 0.162859 | H |
| 7 | persistent voxel noise | 0.047666 | 0.144847 | 0.198311 | 0.083455 | 0.168371 | HAT |
| 8 | motion bursts | 0.045645 | 0.148683 | 0.201965 | 0.085394 | 0.176616 | HAST |
| 9 | slow response and private variation | 0.048038 | 0.155448 | 0.212477 | 0.092543 | 0.185474 | HAST |
| 10 | fast peak and four modes | 0.054603 | 0.155275 | 0.210870 | 0.097469 | 0.187751 | HAST |
| 11 | combined overlap and drift | 0.052414 | 0.164124 | 0.225787 | 0.098058 | 0.195038 | HAST |


## Execution record

The ARM64 image was built from the authorized base with no installs. run.sh records the exact manual Docker arguments. All trials ran offline with two CPUs, the specified thread variables and a 3 GiB cgroup cap. All four controls and both reference pairs use the 260-subject design. The final rebuild changes only the published response limit in the workspace documentation. The peak covers the whole container, including readouts, measured from memory.peak. Elapsed seconds cover the verifier shell, including startup. No time-based accuracy metric is used.

| Trial | Reward | Seconds | Peak MiB | 600 s / time |
| --- | --- | --- | --- | --- |
| final1 | 1.0 | 68 | 414.2 | 8.8× |
| final2 | 1.0 | 51 | 415.3 | 11.8× |
| holdout1 | 1.0 | 67 | 414.3 | 9.0× |
| holdout2 | 1.0 | 57 | 414.2 | 10.5× |
| nop | 0.0 | 5 | 382.0 | 120.0× |
| standalone_bypass | 0.0 | 3 | 382.0 | 200.0× |
| decoupled_or_static | 0.0 | 30 | 425.2 | 20.0× |
| strong_competent_baseline | 0.0 | 80 | 404.4 | 7.5× |


Harbor 0.28.0 loaded the task configuration. The acceptance runs are direct Docker verifier runs, without a live frontier-agent attempt. These results demonstrate discrimination against the controls. Success or failure of any specific blind agent remains unmeasured.

