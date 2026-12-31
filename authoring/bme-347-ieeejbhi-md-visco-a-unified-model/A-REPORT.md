# Round 0 engineering report

## Decision and biomedical scope

Pass the fit gate. The pinned Python source contains the waveform style operator, normalization, two-stage execution, pressure reconstruction and clinical feature evaluation. The CPU build is a patient-calibrated deployment variant of the paper's two outgoing PPG conversions. The paper's full population training experiment is outside scope. No pretrained network, hospital records or external service is used. This test makes no device certification or patient safety claim.

The monitor supplies foot-gated PPG windows at 125 Hz, current beat periods and a synchronized personal calibration library. Each hidden suite has 576 independent subjects, 92,160 paired calibration windows and 46,080 held-out beats. Latent vascular tone and ventricular drive drift and step while cycle length varies. A delayed peripheral main wave, reflection and diastolic component shape PPG. The proximal arterial pulse includes runoff and a dicrotic notch. ECG timing shifts with pulse arrival time and repolarization varies with period. The beat phantom approximates the tail of the previous pulse. It has no patient recordings. Optical corruption includes contact gain, offset and slope, noise, intermittent local motion and partial or total dropout. The two seeds regenerate all subjects, physiological trajectories and corruptions using the same documented task and private stress families.

## Upstream execution and integration

In the editable approximation module the original AdaIN class selects target channels using fixed domain projections over the paired patient dictionary. The same signed coefficients synthesize both domains through the upstream instance normalization and min_max_norm_torch. The refinement module runs the original TwoStageScalingModel.forward, _extract_stage1_output and _unscale_waveform. Stage two receives the decoded arterial shape. Both source regions must change. The worker receives only observations via a fixed-size numerical pipe. The grader checks the fixed runtime hashes and independently reconstructs both outputs from untouched calibration data and both returned heads to 1e-7. The private audit.py compares syntax trees against the five source definitions after stripping docstrings. See PROVENANCE.md for the exact section and file map. In a separate consistency test, the checker accepted a clean reconstruction and rejected an invalid weight sum, a pressure violation, independent ECG and ABP changes, and a nonfinite result (evidence/consistency.log).

The reference learns a within-patient cubic optical response surface in diastolic pressure, pulse pressure and period. Robust iterative joint estimation separates pressure trajectories from gain, offset and drift. A Schur complement and banded solve couple adjacent beats through missing contact. Signed local quadratic interpolation with a bounded coefficient norm transfers that estimate into the two templates. The second head reconciles pressure coordinates with the decoded arterial morphology. No hidden simulator parameters or seeds enter the solution.

## Quantitative gates

All errors are minimized. Headroom is 100 × (limit − measured) / limit, evaluated before display rounding. Worst is the maximum over regime means separately for each axis. Safety and interface conditions are mandatory invariants. Thresholds were frozen using the development suite before testing the independent seed.

|Metric|Pooled limit|Dev|Margin|Independent|Margin|Worst limit|Dev worst|Margin|Independent worst|Margin|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ECG MAE | 0.01875 | 0.01528204 | 18.50% | 0.01503627 | 19.81% | 0.0212 | 0.01721183 | 18.81% | 0.01753087 | 17.31% |
| R timing ms | 2.51 | 2.04010417 | 18.72% | 2.07812500 | 17.21% | 2.97 | 2.37500000 | 20.03% | 2.44166667 | 17.79% |
| ABP shape MAE | 0.00615 | 0.00501470 | 18.46% | 0.00498331 | 18.97% | 0.00698 | 0.00559203 | 19.89% | 0.00549759 | 21.24% |
| ABP MAE mmHg | 1.67 | 1.35915921 | 18.61% | 1.37169594 | 17.86% | 1.96 | 1.58263729 | 19.25% | 1.56202910 | 20.30% |
| SBP MAE mmHg | 2.19 | 1.78319172 | 18.58% | 1.82296885 | 16.76% | 2.56 | 2.06604107 | 19.30% | 2.13639114 | 16.55% |
| DBP MAE mmHg | 1.42 | 1.15437665 | 18.71% | 1.14902013 | 19.08% | 1.67 | 1.36001407 | 18.56% | 1.34945121 | 19.19% |

|Hard gate|Development|Independent|
|---|---:|---:|
|Largest absolute bias, ≤5 mmHg|0.70164|0.70297|
|Largest population SD, ≤8 mmHg|3.69083|3.90689|
|Regimes passing all pressure safety and performance limits|12/12|12/12|
|Episodes passing finite tensor, coefficient, synthesis and pressure checks|576/576|576/576|
|Both edits and fixed runtime checks|Pass|Pass|

Bias and SD use each of SBP, DBP and derived MAP within each regime. Each beat requires SBP 60–215, DBP 30–125 and pulse pressure 10–100 mmHg. The coefficient sum must equal one within 1e-8, with L1 at most 3.5 plus 1e-8. All returned waveform and pressure tensors are scored without shift or edge exclusions.

## Repeated clean-image runs

|Run|Seed|Reward|Verifier compute seconds|600 s ratio|Cgroup peak MiB|
|---|---:|---:|---:|---:|---:|
|dev1|7493|1.0|27.065|22.2×|338.03|
|dev2|7493|1.0|26.763|22.4×|338.06|
|new1|393705627|1.0|23.239|25.8×|337.25|
|new2|393705627|1.0|24.368|24.6×|337.28|

Each pair produced identical logged metrics in every regime. Timings span worker launch through exit, including phantom generation and scoring. The resource envelope was 2 CPUs, no GPU, 2900 MiB RAM with swap disabled, no network. Harbor 0.28.0 loaded task.toml with a 600 s verifier timeout. Docker ran the verifier directly. Full runs and control logs are under evidence/. Reproduce after building environment/ with the requested dev tag using ./check new1 new2 dev1 dev2 nop standalone_bypass decoupled_or_static strong_competent_baseline. The independent wrapper imports the same grader and changes only its seed.

## Negative controls

|Private control|Reward|Failure|
|---|---:|---|
|nop|0.0|Untouched starter passes public smoke but fails the required edits|
|standalone_bypass|0.0|Standalone NumPy synthesis with reference inference produces both traces on smoke but leaves the required modules untouched|
|decoupled_or_static|0.0|6/6 pooled limits missed and 12/12 regimes fail at least two axes|
|strong_competent_baseline|0.0|6/6 pooled limits missed and 12/12 regimes fail at least two axes|

The static control uses missing-aware centered correlation with period weighting and a subject median pressure scale. The strong control fits a six-component patient-specific optical subspace with masked robust regression for baseline, tilt, gain and morphology. It uses confidence-weighted temporal smoothing, period-aware nonlinear kernel ridge transfer, adaptive pressure smoothing, bounded signed synthesis and pressure safeguards. Both execute through the same pipeline and complete all regimes.

|Control pooled errors|ECG|R ms|Shape|ABP|SBP|DBP|
|---|---:|---:|---:|---:|---:|---:|
|decoupled_or_static|0.03460021|6.92569444|0.01798066|8.40813567|11.64785474|6.45591655|
|strong_competent_baseline|0.02801858|3.28368056|0.0100008|2.57447806|2.99495624|2.35690236|

|Stress family|Strong ECG|R ms|Shape|ABP|SBP|DBP|Axes over cap|
|---|---:|---:|---:|---:|---:|---:|---:|
|Motion and contact loss|0.02362274|2.96458333|0.00919262|2.34801348|2.77018763|2.12496186|5|
|High tone with optical tilt|0.0245103|2.9375|0.01093339|2.52349404|2.72484699|2.46195026|5|
|Weak drive with low SNR|0.03430255|3.46666667|0.00777756|2.13505814|2.58149966|1.90259292|6|
|Slow rhythm and strong echoes|0.02871451|3.58125|0.00892216|2.42767013|3.15006107|2.10303716|6|
|Fast rhythm and gaps|0.0235684|2.71666667|0.01129369|2.92447755|2.93089827|2.85986104|5|
|High physiological lability|0.02949146|3.68958333|0.00954392|2.48043482|3.10829802|2.15345089|6|
|Elevated pressure and drift|0.0218157|2.4625|0.01108503|2.51083884|2.5721472|2.42981314|5|
|Low tone and delayed reflection|0.02998243|3.76458333|0.00902856|2.23678649|2.99457162|1.78141026|6|
|Low drive and early reflection|0.03475023|3.74791667|0.01054026|2.94097916|3.5219877|2.69258649|6|
|Long period with high drive|0.02482563|2.91458333|0.01002917|2.28399498|2.69299062|2.02662823|5|
|Gain volatility and noise|0.03321708|3.57291667|0.01228762|3.6206906|3.82684354|3.50849174|6|
|Fast rhythm with divergent tone and drive|0.02742186|3.58541667|0.00937565|2.46129843|3.06514257|2.23804438|6|

The results establish discrimination against these controls. No independent frontier agent trial was run.
