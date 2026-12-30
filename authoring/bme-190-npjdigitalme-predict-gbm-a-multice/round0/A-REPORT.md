# Role A verification record

## Scope and coupling

The task exercises retrospective longitudinal MRI registration and equal-volume target comparison. See PROVENANCE.md for the precise paper, version, operators and implementation boundaries. Each pair is a 36 × 40 × 32 skull-stripped T1c/T2 digital head with curved tissue interfaces, synthetic gyri, ventricular horns, fluid, baseline core, edema, treatment cavity and recurrent foci. Spacing varies through plane. The post-treatment observation combines a known inverse sampling geometry, tissue displacement near the resection, independent receive bias and noise, and regime-specific artifacts. There are no patient data or external model requirements. This is a geometric phantom assay, without any assertion of clinical validity.

The in-memory adapter uses the centred physical affine conversion from norm_ss_coregistration.py. The submission must change that module and the upstream plan evaluator. Hooks check the affine, margin and ranked plan calls. The fixed pipeline transports both recurrence indicators with the returned field. Treatment volume, risk ordering, deterministic fallback on insufficient positive support and fractional recurrence coverage run through the adapted upstream evaluation code. The private scorer rebuilds plans independently with lexicographic sorting and recomputes all four coverage values. Target-region field error depends on both masks. A large motion correction that improves image agreement can distort local volumes, introduce inverse inconsistency or move recurrent tissue across a target boundary. Identity is perfectly cycle consistent but inaccurate.

The reference estimates a shared three-component reverse displacement and two spatial receive gains on a physical cosine basis, with two resolutions, robust residuals, missing-tissue masking and separate spectral penalties. It uses analytic gradients of cubic spline samples in C++, preconditioned quasi-Newton optimization and numerical inversion with trilinear extension. The plan patch makes both the margin and distance fallback spacing aware. A forward simulation in the scorer is independent of the inverse solver. No network training or fitted weights are used. The original neural initializer, external growth containers, clinical files and subject identifiers are absent.

## Scoring

The four binding axes have two locks. Relative headroom is 100 × (limit − measured error) / limit. Worst local usage is the largest ratio to the applicable regime ceiling, across the 12 regimes. Means first give each pair equal weight. The exact plan and coverage requirements and every safety bound remain mandatory even if both mean tests pass.

| Axis | Cap | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| Endpoint mm | 0.174 | 0.1405515 | 19.22% | 0.1456319 | 16.30% |
| Target mm | 0.175 | 0.1439687 | 17.73% | 0.1418605 | 18.94% |
| Log volume | 0.0189 | 0.0152312 | 19.41% | 0.0156609 | 17.14% |
| Transport | 0.0427 | 0.0342770 | 19.73% | 0.0327421 | 23.32% |
| Worst local usage, Endpoint mm | 1 | 0.8227294 | 17.73% | 0.8348584 | 16.51% |
| Worst local usage, Target mm | 1 | 0.8146265 | 18.54% | 0.7913979 | 20.86% |
| Worst local usage, Log volume | 1 | 0.8221062 | 17.79% | 0.8206362 | 17.94% |
| Worst local usage, Transport | 1 | 0.8085158 | 19.15% | 0.8231311 | 17.69% |

Safety checks below are hard exclusions, independent of the four calibrated objectives. The verifier evaluates both fields over every full grid for determinant bounds. Coverage and cycle bounds apply per pair.

| Check | Required | Dev | Fresh |
|---|---:|---:|---:|
| Worst absolute coverage error | ≤ 0.04 | 0.0252551 | 0.0189137 |
| Worst cycle RMS (mm) | ≤ 0.085 | 0.0667500 | 0.0631317 |
| Minimum determinant | ≥ 0.30 | 0.4534670 | 0.4052037 |
| Maximum determinant | ≤ 2.85 | 2.2039445 | 2.4875839 |
| Field components | ≤ 25 mm magnitude | pass | pass |
| Plan masks, core retention, fixed volume and brain clipping | exact | 72/72 | 72/72 |
| Coverage agreement with own field | ≤ 1e-7 | 288/288 | 288/288 |
| Integration, finiteness, shapes | every pair | pass | pass |

## Negative controls

Order in every numeric tuple is endpoint, target, log volume, transport. The first two checks reject an unchanged module before scoring any pairs. The separate bypass directory contains a complete alternate copy with the strong solver. The affine-only variant uses foreground centroid correction and exact physical planning. The competent control is a full three-level cubic B-spline free-form registration with robust loss, joint receive-field estimates, bending regularization, exact auto-differentiation, L-BFGS, a twice-sampled cubic intensity lattice, numerical inverse and the same physical planning repairs. Calibration explored grid penalties and interpolation resolution and retained the stronger variant. There are no injected errors or reduced evaluation cases.

| Control | Reward | Pooled results or rejection | Regimes failing at least two axes |
|---|---:|---|---:|
| nop | 0.0 | original modules untouched | n/a |
| standalone_bypass | 0.0 | original modules untouched | n/a |
| decoupled_or_static | 0.0 | 3.096879 / 3.594678 / 0.133499 / 0.556826 | 12 |
| strong_competent_baseline | 0.0 | 0.210958 / 0.223956 / 0.021016 / 0.060988 | 6 |

Regime means below use the same order. Failed axis numbers are one-based and use regime limits, without counting separate safety failures.

| Regime | Tier | Dev | Fresh | Strong | Strong failed axes |
|---|---|---|---|---|---|
| 1 clean | low | 0.098106 / 0.080611 / 0.011972 / 0.017138 | 0.095801 / 0.073104 / 0.011950 / 0.017423 | 0.157016 / 0.150353 / 0.017119 / 0.044992 | 4 |
| 2 drift | higher | 0.215653 / 0.262310 / 0.021706 / 0.059428 | 0.225412 / 0.239257 / 0.022978 / 0.058114 | 0.244646 / 0.280126 / 0.023799 / 0.075284 | 4 |
| 3 noisy | higher | 0.179106 / 0.165191 / 0.017778 / 0.036417 | 0.179964 / 0.174547 / 0.018511 / 0.040520 | 0.274155 / 0.293504 / 0.024932 / 0.069539 | 1 |
| 4 cavity | low | 0.087181 / 0.124711 / 0.010764 / 0.034838 | 0.091113 / 0.122046 / 0.011226 / 0.033571 | 0.176180 / 0.233374 / 0.019102 / 0.081200 | 2, 3, 4 |
| 5 multifocal | low | 0.142509 / 0.107352 / 0.015497 / 0.026292 | 0.132073 / 0.128157 / 0.015162 / 0.036218 | 0.210640 / 0.189987 / 0.020993 / 0.056198 | 1, 2, 3, 4 |
| 6 distant | higher | 0.127508 / 0.118417 / 0.013774 / 0.033229 | 0.136884 / 0.134849 / 0.014793 / 0.028935 | 0.187854 / 0.168366 / 0.018558 / 0.049429 | none |
| 7 thick | low | 0.108459 / 0.116879 / 0.012358 / 0.022337 | 0.099719 / 0.100096 / 0.011287 / 0.023978 | 0.234132 / 0.254245 / 0.021739 / 0.055661 | 1, 2, 3, 4 |
| 8 coil | higher | 0.188132 / 0.196479 / 0.020506 / 0.056081 | 0.217035 / 0.154663 / 0.021832 / 0.025852 | 0.183980 / 0.175465 / 0.019596 / 0.044596 | none |
| 9 ghost | low | 0.150559 / 0.152344 / 0.015702 / 0.035575 | 0.143116 / 0.149574 / 0.015563 / 0.030742 | 0.201558 / 0.227002 / 0.020473 / 0.062475 | 1, 2, 3, 4 |
| 10 small | low | 0.098499 / 0.085320 / 0.011574 / 0.021560 | 0.102721 / 0.094070 / 0.011599 / 0.019927 | 0.213115 / 0.219954 / 0.020401 / 0.067171 | 1, 2, 3, 4 |
| 11 drop | low | 0.118443 / 0.132308 / 0.013393 / 0.031410 | 0.127834 / 0.123008 / 0.013654 / 0.032340 | 0.208243 / 0.225177 / 0.021517 / 0.055508 | 1, 2, 3, 4 |
| 12 mixed | higher | 0.172464 / 0.185702 / 0.017750 / 0.037020 | 0.195911 / 0.208955 / 0.019377 / 0.045286 | 0.239982 / 0.269919 / 0.023959 / 0.069804 | none |

## Execution evidence

Built environment/ with Docker on aarch64 using bmebench-base-physics-robotics:arm64 and the exact development tag bmebench-a-bme-190-npjdigitalme-predict-gbm-a-multice:dev. CPU-only execution suffices. No GPU or compose reservation. See run.sh for network isolation, two CPUs, all four thread caps, a 3 GiB cgroup limit and automatic removal. Each run starts from the image, mounts tests and the reference and control scripts read-only, applies one candidate, runs the public smoke, then invokes the Harbor test entry point and reads the reward and cgroup memory peak.

The initial serial 120-pair pilot exceeded 120 seconds under shared load. Final suites use six independent subjects in each of the same twelve regimes, with one phantom prepared ahead in the parent process. Worker inputs contain no latent displacements. Dev uses seed 9261. The independent final stress suite uses seed 417596082, with holdout.py identical to tests/verify.py except for that seed. Both suites were run twice with clean workspaces. Hashes cover all submitted field bytes in case order.

| Run | Reward | Verify seconds | Timeout ratio | Cgroup peak MiB | Field SHA-256 |
|---|---:|---:|---:|---:|---|
| dev1 | 1.0 | 57.663 | 10.41× | 141.43 | 8529145298b42ec37af5fdc1515506e3085f15b5455b01ffc97c46fc2303c1f4 |
| dev2 | 1.0 | 54.145 | 11.08× | 142.34 | 8529145298b42ec37af5fdc1515506e3085f15b5455b01ffc97c46fc2303c1f4 |
| fresh1 | 1.0 | 68.869 | 8.71× | 142.28 | 27a7f914ecd38b577a1f16b3dc9690fc150540cd7f5030091417ae47689e8c47 |
| fresh2 | 1.0 | 62.492 | 9.60× | 141.71 | 27a7f914ecd38b577a1f16b3dc9690fc150540cd7f5030091417ae47689e8c47 |
| blind1 | 1.0 | 63.708 | 9.42× | 141.09 | 1d12ba7a3590b53d9a7e187fb58f9ad6e88002507cee1418481bae9273a09189 |
| blind2 | 1.0 | 59.746 | 10.04× | 142.25 | 1d12ba7a3590b53d9a7e187fb58f9ad6e88002507cee1418481bae9273a09189 |

## Calibration and freeze audit

The independent stress run passed with the original 0.265 mm high-noise endpoint ceiling. Its largest regime mean of 0.225412 mm left 14.94% local headroom. The final ceiling was rounded to 0.270 mm to protect the fairness margin. Pooled limits and reference code stayed fixed. Both suites and all four negative controls were rerun after this change. Pre-rounding records are in calibration/before-rounding/.

An additional independent seed 693605101 was fixed only after the ceiling change. Its evaluator differs solely in SEED. The two blind runs use that seed. No thresholds were fitted to this additional set.

| Blind diagnostic | Error | Margin |
|---|---:|---:|
| Endpoint mm | 0.1432881 | 17.65% |
| Target mm | 0.1387956 | 20.69% |
| Log volume | 0.0154814 | 18.09% |
| Transport | 0.0327091 | 23.40% |

For transparency the maximum local usage by axis on this extra set is 0.832397 / 0.715572 / 0.829478 / 0.748600. The secondary target and transport ceilings have more reserve here than on the calibration and first independent suites. The four pooled margins still fall within the specified band. All local tests and physical safeguards pass.

Private operator_checks.py also tested a point exactly at the physical margin, stable ties, sparse expansion, empty mass, physical Jacobians, off-grid sampling, border extension and affine centering. See operator_checks.log. The anonymity and source-hash checks are reproducible with audit.py.

Exact logs are in the private authoring directory. The tests exercise the Docker entry point directly. No frontier-agent trial or external clinical validation is claimed. See PUBLIC-HANDOFF.md for public hashes and audit scope.
