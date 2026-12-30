# Role A repair verification

The repaired solver passed the independent 36-assay suite under the original limits. Every limit was subsequently tightened. The final Docker checks and native Harbor 0.28.0 jobs used the stricter limits. Harbor rewarded oracle 1.0 and nop 0.0 with zero errors.

## Execution and repair

The immutable pipeline calls the upstream DIA-NN reader, aligns shuffled metadata, excludes contaminants and null genes, and executes the AnnData feature filter. At least 51 of 72 sites in one niche suffice. The first hook estimates response before the pipeline copies raw and response layers and subtracts response. The second hook receives only that assay and restores the biological matrix. The static control still runs the original Gaussian imputer. The reference replaces its estimator. Both full-file hashes, both protected prefixes, permissions and function identity checks passed. See PROVENANCE.md for the paper mapping.

The response estimator alternates robust window and cubic spline fits with shared biological subspaces. Rotation and robust regression separate concentrated protein modules from the technical surface. Reducing unsupported spline flexibility improves extrapolation across elution gaps. Clipping, subtracting the column mean and scaling saturated columns preserves the response gauge. Whitening has a norm floor of 1e-8 and weighted normal equations have a small diagonal floor.

Masked group medians fall back to the paired niche, then the protein and finally 20. The spatial iteration tapers distances within each section and limits isolated leverage. The final robust Gauss–Newton fit combines positive per-cell abundance on the linear scale with regularized niche, slide, interaction and program effects in log space. This shares information across both slides even for markers with no local detections. Estimated residual variance shrinks each protein's within-slide deviations, retaining individual site variation without imposing tissue structure on flat markers. The result is clipped to [0,40].

The public smoke passed before and after installation. In this checkout seed 245100 had no empty retained group. Seed 245117 had three empty groups affecting two proteins. Both ran in every dev verification. The separate repair/edges.py regression also exercised a completely unmeasured niche, constant data, zero factor loadings and saturation of both outputs. See repair/edge.log.

## Evidence and limits

The generator, score computation and integrity logic are unchanged. Only CEILINGS changed in grade.py. The contract also clarifies missing groups, distance ties and repeat tolerance. The first revision passed the original checks on dev and calibration offsets 279651 and 820153 (repair/v10_*.json). Its first stress check at offset 1548112 passed but spatial headroom reached 31.18% on the worst regime. Results from that check are retained in repair/preliminary. This motivated explicitly pooling the residual variance across proteins when the clean observation count is small, and tighter ceiling calibration. The earlier stress set became calibration data. A second check at offset 64014243 passed, but three worst margins ranged from 24.50% to 26.63%. Only the response, contrast and spatial worst ceilings were tightened again. The solver stayed fixed during that threshold revision. These results are in repair/second. None of these draws is presented as the final holdout.

At offset 394849994, the previous model passed. One worst margin was 24.11%. The contrast worst ceiling was subsequently tightened from 0.0660 to 0.0655. This ceiling change did not affect predictions. For clarity, this stress suite is included in the calibration history. Its earlier results are in repair/third.

A check at 1210355471 exposed 11.13% spatial worst headroom in heavy interference (repair/fourth). Increasing the estimated projection-noise penalty and retaining a smaller fraction of site residuals recovered 16.27% there. No limits changed. That draw is also calibration data. The frozen reference was checked in Docker against the original grader (repair/frozen.json). Its 56 checks passed and the dev scores match to 1e-10.

Five further checks exposed residual sensitivity to censoring. At offset 2261027974, the earlier solver scored 55/56 twice. Missing RMSE in the abrupt-step regime reached 0.13643 against 0.1350. Very weak markers with only one or two detections could be dominated by positive interference. The final model estimates the background loss rate from bright proteins and fits a per-assay detection transition on the calibrated signal plus response. A Bernoulli score and Fisher information enter the same weighted fit as the observed intensities. Sparse groups borrow more across sections, with stronger regularization on weak proteins and reduced dependence on isolated high readings. The reference also balances the projection-noise estimate with site residual retention. The missing-value ceiling stayed fixed throughout this repair. All five sets were rerun and are labeled as regression tests below.

The final prospective holdout at offset 3191345187 was drawn after the last model change. See repair/final.sha256 for the pre-release freeze, repair/final/new1.json and new2.json for the initial results, and repair/release for the published configuration. Seeds equal 243100 + 1000 times the regime index + 17 times the replicate index + offset. Each suite has 12 regimes and three assays per regime. Only the temporary grader call in the stress container passes this offset. All suites share the same physical profiles. No agent trial was conducted with a frontier model.

The initial holdout passed twice with margins of 18.53–23.64%. On dev the worst spatial RMSE was 0.11373588, giving 13.84% against the intermediate 0.1320 limit. Based on dev alone, the published worst spatial ceiling is the smallest multiple of 0.001 allowing 15% headroom, namely 0.1340. This adjustment followed the holdout run. It remains tighter than the original 0.2000. Neither predictions nor seeds changed. Dev and the holdout were each run twice again, the four controls were rerun and Harbor was rerun. All six auxiliary suites had already passed twice at the stricter intermediate limit. Their headroom below is recomputed against the published limit from the archived unrounded RMSEs.

Headroom is 100 times one minus RMSE divided by its ceiling. Each pair below is pooled / maximum regime mean. Grading uses unrounded values. The table rounds for display.

| Metric | Original ceilings | Final ceilings | Dev RMSE | Dev margin % | Stress RMSE | Stress margin % | Holdout RMSE | Holdout margin % |
|---|---|---|---|---|---|---|---|---|
| Response | 0.1005 / 0.1200 | 0.0705 / 0.0815 | 0.056970 / 0.067534 | 19.19 / 17.14 | 0.056734 / 0.066128 | 19.53 / 18.86 | 0.055431 / 0.063252 | 21.37 / 22.39 |
| Missing | 0.1375 / 0.1460 | 0.1240 / 0.1350 | 0.099398 / 0.106627 | 19.84 / 21.02 | 0.100108 / 0.106436 | 19.27 / 21.16 | 0.098986 / 0.105054 | 20.17 / 22.18 |
| Interference | 0.1335 / 0.1440 | 0.1180 / 0.1275 | 0.094690 / 0.101773 | 19.75 / 20.18 | 0.094840 / 0.100519 | 19.63 / 21.16 | 0.094237 / 0.099684 | 20.14 / 21.82 |
| Clean | 0.1160 / 0.1270 | 0.1065 / 0.1150 | 0.084491 / 0.092323 | 20.67 / 19.72 | 0.084610 / 0.090084 | 20.55 / 21.67 | 0.083702 / 0.087820 | 21.41 / 23.64 |
| Contrast | 0.0640 / 0.0710 | 0.0515 / 0.0655 | 0.042138 / 0.055650 | 18.18 / 15.04 | 0.041909 / 0.050632 | 18.62 / 22.70 | 0.041958 / 0.051734 | 18.53 / 21.02 |
| Spatial | 0.1680 / 0.2000 | 0.1100 / 0.1340 | 0.092664 / 0.113736 | 15.76 / 15.12 | 0.090645 / 0.107048 | 17.60 / 20.11 | 0.087309 / 0.101975 | 20.63 / 23.90 |

## Regression suites used during repair

The earlier solver passed the first suite with 31.69% headroom on the worst spatial score. Four additional offsets were specified in repair/fifth/plan.md to check variability. The prior outputs, including the failure, remain in repair/fifth/final. This table reports the final solver on those same five suites. No draw was excluded. Each suite was run twice and graded independently using all 12 ceilings. Each reward is based solely on that suite. The averages below summarize repeated measurements and do not determine the reward.

| Offset | Response % | Missing % | Interference % | Clean % | Contrast % | Spatial % |
|---|---|---|---|---|---|---|
| 2257027962 | 23.72 / 25.67 | 21.23 / 22.49 | 21.01 / 24.44 | 22.08 / 24.80 | 19.13 / 24.39 | 25.06 / 30.87 |
| 2258027965 | 21.76 / 22.15 | 20.65 / 24.14 | 20.45 / 23.86 | 21.48 / 24.10 | 18.61 / 18.89 | 19.50 / 24.87 |
| 2259027968 | 21.81 / 27.61 | 20.61 / 24.67 | 20.34 / 24.22 | 21.50 / 25.00 | 18.87 / 24.61 | 20.16 / 26.93 |
| 2260027971 | 20.83 / 22.01 | 19.22 / 16.27 | 19.96 / 23.29 | 21.13 / 24.30 | 18.64 / 24.94 | 19.92 / 22.80 |
| 2261027974 | 22.60 / 26.61 | 18.92 / 17.28 | 20.24 / 24.11 | 21.61 / 24.71 | 19.79 / 25.18 | 20.88 / 23.60 |
| Mean | 22.14 / 24.81 | 20.12 / 20.97 | 20.40 / 23.99 | 21.56 / 24.58 | 19.01 / 23.60 | 21.11 / 25.82 |

Across the five regression suites, 39 of 60 unrounded margins were within 15–24%. The minimum was 16.27% and the maximum was 30.87%. The requested interval does not hold for every seed. The complete results remain available to Role B.

## Docker execution

The offline ARM64 runs used the authorized image, root installer, isolated nobody worker, two CPUs, thread caps of two, no GPU and a 3 GiB cgroup with swap disabled. All 36 assay rows agree at verifier reporting precision across repeats. All aggregate score differences are below 1e-10. Each worker also repeated its first assay after all others.

| Run | Reward | Checks | Total s | Worker s | Worker GiB | Cgroup peak GiB | Repeat error |
|---|---:|---:|---:|---:|---:|---:|---|
| new1 | 1.0 | 56/56 | 21.004 | 16.298 | 0.2769 | 0.495 | max_abs_diff A=1.076e-13, X=2.274e-13 |
| new2 | 1.0 | 56/56 | 21.848 | 16.097 | 0.2785 | 0.501 | max_abs_diff A=1.076e-13, X=2.274e-13 |
| dev1 | 1.0 | 56/56 | 19.052 | 14.245 | 0.2801 | 0.497 | max_abs_diff A=1.503e-13, X=1.990e-13 |
| dev2 | 1.0 | 56/56 | 18.671 | 13.316 | 0.2767 | 0.498 | max_abs_diff A=1.503e-13, X=1.990e-13 |
| stress1 | 1.0 | 56/56 | 27.778 | 20.791 | 0.2774 | 0.499 | max_abs_diff A=8.538e-14, X=9.948e-14 |
| stress2 | 1.0 | 56/56 | 24.151 | 17.005 | 0.2753 | 0.497 | max_abs_diff A=8.538e-14, X=9.948e-14 |
| extra1 | 1.0 | 56/56 | 26.715 | 19.877 | 0.275 | 0.501 | max_abs_diff A=3.357e-14, X=1.883e-13 |
| extra2 | 1.0 | 56/56 | 22.619 | 16.32 | 0.2762 | 0.500 | max_abs_diff A=3.357e-14, X=1.883e-13 |
| hold1_1 | 1.0 | 56/56 | 24.823 | 18.265 | 0.2786 | 0.496 | max_abs_diff A=1.109e-13, X=1.421e-13 |
| hold1_2 | 1.0 | 56/56 | 19.542 | 14.098 | 0.2783 | 0.498 | max_abs_diff A=1.109e-13, X=1.421e-13 |
| hold2_1 | 1.0 | 56/56 | 22.695 | 15.097 | 0.2736 | 0.494 | max_abs_diff A=5.462e-14, X=7.994e-14 |
| hold2_2 | 1.0 | 56/56 | 24.069 | 17.832 | 0.2764 | 0.493 | max_abs_diff A=5.462e-14, X=7.994e-14 |
| hold3_1 | 1.0 | 56/56 | 26.449 | 20.037 | 0.2738 | 0.493 | max_abs_diff A=4.165e-12, X=6.498e-12 |
| hold3_2 | 1.0 | 56/56 | 24.261 | 16.322 | 0.272 | 0.494 | max_abs_diff A=4.165e-12, X=6.498e-12 |
| hold4_1 | 1.0 | 56/56 | 26.498 | 18.89 | 0.2763 | 0.498 | max_abs_diff A=5.107e-14, X=2.593e-13 |
| hold4_2 | 1.0 | 56/56 | 24.658 | 18.753 | 0.2754 | 0.496 | max_abs_diff A=5.107e-14, X=2.593e-13 |
| nop | 0.0 | 44/56 | 11.781 | 7.18 | 0.142 | 0.375 | max_abs_diff A=0.000e+00, X=0.000e+00 |
| standalone_bypass | 0.0 | 44/56 | 12.089 | 6.968 | 0.1384 | 0.374 | max_abs_diff A=0.000e+00, X=0.000e+00 |
| decoupled_or_static | 0.0 | 44/56 | 12.239 | 7.55 | 0.1396 | 0.372 | max_abs_diff A=0.000e+00, X=0.000e+00 |
| strong_competent_baseline | 0.0 | 44/56 | 21.488 | 16.222 | 0.2178 | 0.443 | max_abs_diff A=0.000e+00, X=0.000e+00 |

The slowest manual reference run used 27.778 s of 600 s (21.6× allowance). Each pass includes five integrity and permissions checks, two resource checks, 36 assay checks, one repeat check and 12 quantitative limits. Output bounds are mandatory on every assay.

## Control discrimination

The starter uses zero response and seeded Gaussian recovery. The standalone pandas bypass runs its own reader and group medians on the smoke input, leaving the required path untouched. It therefore receives the starter score. The static variant estimates one offset per run and uses upstream imputation. The strong solver combines Huber regression over windows and elution basis functions, repeated recentering, paired fallback, composition and group regression, smoothed rank-11 spectral shrinkage, variance shrinkage and residual blending. All four completed normally and failed on numerical quality. The strong solver exceeded at least two worst ceilings in 12 of 12 regimes.

| Control | Response | Missing | Interference | Clean | Contrast | Spatial |
|---|---|---|---|---|---|---|
| nop | 1.017145 / 1.240242 | 1.774854 / 2.043374 | 2.251005 / 2.376902 | 1.009824 / 1.226102 | 1.245658 / 2.044565 | 0.513358 / 0.582387 |
| standalone_bypass | 1.017145 / 1.240242 | 1.774854 / 2.043374 | 2.251005 / 2.376902 | 1.009824 / 1.226102 | 1.245658 / 2.044565 | 0.513358 / 0.582387 |
| decoupled_or_static | 0.748142 / 0.961284 | 1.531658 / 1.762801 | 2.123054 / 2.198288 | 0.751779 / 0.962450 | 0.909131 / 1.608590 | 0.486338 / 0.552224 |
| strong_competent_baseline | 0.115215 / 0.138231 | 0.172915 / 0.213166 | 0.183798 / 0.245370 | 0.132255 / 0.156052 | 0.114677 / 0.167983 | 0.259749 / 0.271618 |

| Strong baseline regime | Response | Missing | Interference | Clean | Contrast | Spatial | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---:|
| regime_00_baseline_balanced | 0.105250 | 0.150197 | 0.166179 | 0.122917 | 0.101990 | 0.250690 | 6 |
| regime_01_slide_confounded_batch | 0.112345 | 0.165095 | 0.172191 | 0.128366 | 0.120998 | 0.263079 | 6 |
| regime_02_abrupt_step_regimes | 0.104693 | 0.180863 | 0.183052 | 0.123920 | 0.095405 | 0.258886 | 6 |
| regime_03_raster_spatial_drift | 0.108774 | 0.168443 | 0.174504 | 0.127123 | 0.103642 | 0.260761 | 6 |
| regime_04_severe_elution_gaps | 0.113324 | 0.145939 | 0.170993 | 0.125479 | 0.099475 | 0.259356 | 6 |
| regime_05_heavy_mnar_censoring | 0.113655 | 0.172966 | 0.167619 | 0.126196 | 0.107128 | 0.269798 | 6 |
| regime_06_heavy_ion_interference | 0.130051 | 0.213166 | 0.245370 | 0.156052 | 0.112994 | 0.248331 | 6 |
| regime_07_strong_window_distortion | 0.110823 | 0.171899 | 0.187490 | 0.128328 | 0.105182 | 0.262196 | 6 |
| regime_08_nonlinear_cell_mixture | 0.108423 | 0.160066 | 0.169351 | 0.124666 | 0.099764 | 0.263996 | 6 |
| regime_09_asymmetric_recurrence_programs | 0.132201 | 0.181544 | 0.189277 | 0.146126 | 0.167983 | 0.262848 | 6 |
| regime_10_focal_local_hotspots | 0.104812 | 0.158255 | 0.166968 | 0.123247 | 0.098178 | 0.271618 | 6 |
| regime_11_compound_adversarial | 0.138231 | 0.206549 | 0.212581 | 0.154643 | 0.163382 | 0.245428 | 6 |

## Reproduction

From the task directory, build environment with the tag bmebench-a-bme-243-naturemethod-opendvp-an-experiment:dev. From this private directory run bash repair/release.sh dev new nop standalone_bypass decoupled_or_static strong_competent_baseline and bash repair/release-harbor.sh. The raw release reports and native jobs are in repair/release and repair/release-harbor. Auxiliary evidence and pre-release history are in repair/final. Use run.sh oracle with a numeric seed offset to reproduce individual suites. The private inventory records task hashes. The original review and its historical status are preserved separately. The old calibration and results directories predate the independent grader.
