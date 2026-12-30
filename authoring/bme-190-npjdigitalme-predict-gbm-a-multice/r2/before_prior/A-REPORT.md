# Round 2 | Role A verification

## System boundary

The solver still edits the two upstream-derived modules for centred physical registration and equal-volume target evaluation. The application interface, initial implementations, fixed pipeline, coverage operator and shape-only smoke are byte-for-byte compatible with Round 1. PROVENANCE.md maps the cached repository and article to these operations. The Apache license is unchanged. All patient anatomy, scanner physics and resource limits are synthetic benchmark choices. There is no network inference, training data, patient advice, delivered-dose simulation or claim about a particular acquisition protocol in the original cohort.

The irreversible decision is the preoperative pair of target masks. The pipeline commits them before longitudinal alignment and compares both subsequent audits to that commitment. The verifier repeats cases with altered follow-up data. Labels stay in nominal coordinates. Each observed stack has four rigid packet poses with zero-sum translations and rotation vectors and four gain perturbations. The opposing phase displacements change both the physical point inside each rotation and the local signal density. Anatomy is sampled at the displaced point. A first-order response then carries signal across adjacent planes, including packet changes, in increasing axial or decreasing coronal order. Skull-strip gaps reset the state. Both exams are available in full to the solver.

Wrong relative alignment can violate the trace-free strain metric even when determinants look correct. Recurrence moves into baseline coordinates and both committed targets move into follow-up coordinates, each under separate occupancy and conservative volume rules. The grader verifies the two adjoint identities for intersection mass, every returned mass bin and total, and every coverage entry. Each case has a joint localization and coverage error budget. Physical exclusions include full-grid determinants, all six signed tetrahedron orientations per cell, displacement magnitude and inverse consistency. The five pooled limits are individually below the corresponding mean local limits. Each local limit can reject a failure concentrated in one cohort.

## Numerical reference and calibration

The reference removes the ordered readout response, fits two stacks with rotational packet parameters, gain drift and one susceptibility field, and evaluates the anatomical map inside the scanner warp. A C++ kernel differentiates the trilinear field composition, cubic intensity interpolation, and the two-neighbour phase derivative. The spectral objective uses two spatial resolutions. It estimates attenuation and ghost replicas between fits. In larger tissue voids the cavity and mapped preoperative core jointly anchor the expansion prior. The final forward field is the inverse of the nominal reverse map. The solver never sees private truth, seeds or regime labels.

Development used seed offset 684127. Additional calibration used 556419, 420785913 and 197231767. A pilot exposed a 0.01114 mm reference inverse residual at an exterior face. The generator now refines unconverged samples with the exact clamped extension. A previous fit on 197231767 failed the new patient check on compound subject 033. The cavity and ghost corrections reduced that subject's target RMS from 0.49949 to 0.28396 mm. The complete repair rerun passed all 203 preliminary checks. Those experimental runs are excluded from the final validation claims.

The first qualification pass on 812953643 earned 1.0 twice, but resection transport had 32.01% slack. This seed joined calibration. The final limits tighten all five resection axes. The case envelope also accounts for displacement across both brains, and extrapolated displacements are bounded in the reference to avoid unconstrained excursions beyond the skull. No candidate output is clipped in the verifier.

The first independent seed after the freeze was 965129371. All gates passed, with three margins below the authoring target of 15%. Three additional independent seed offsets (20495183, 472021611 and 593725217) were fixed together before further validation. No solver, data model, grader, cap or public file changed during these runs. The results below include all four cohorts. The validation driver changes only the master seed. All generated patient seeds, including retry ranges, are disjoint across the development, calibration and validation populations. The solver, phantom, thresholds, grader and contract were hashed before this run. Each graded cohort contains 40 patients in each of four regimes. Cohort-level accuracy uses unrounded float64 means. No case is dropped after inference.

## Controls and historical replay

The winner is the pair of source files in a-controls/r1_winner. The extraction script replays the successful workspace edits in the saved trajectory at steps 12, 13, 23, 29, 36, 37, 43, 54, 64, 82 and 85. The archived Docker replay scored 1.0 on all 198 checks. All 197 records other than peak RSS match the original Harbor trial exactly, including the reported metrics for all 160 subjects. The same source hashes enter the hardened pipeline directly. Its joint Gauss–Newton fit estimates translations, receive profiles, phase and surgical-bed parameters, with a constrained inverse. The point-sampling model misses the new pose, density, warp composition and slice history.

The strong control is a complete joint brightness-constancy implementation. It corrects the directional response and estimates full rigid packet rotations, translations, gains, smooth bias, phase and anatomy with robust multiresolution optimization. It uses the common first-order additive approximation to warp composition and lets low-frequency gain account for signal changes. The frozen source and patch are private. The decoupled control uses exact planning and the centred affine with a foreground-centroid correction. The standalone control installs the full reference in a separate tree and passes smoke there. The untouched control leaves every starter byte intact.

| Run | Reward | Checks | Failed regimes | Failed ceilings | Displacement mm | Target mm | Log J | Strain | Transport | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 17/203 | 4/4 | 25/25 | 0.984911 | 0.900900 | 0.057392 | 0.063207 | 0.140825 | 263.271 | 416.02 |
| strong_competent_baseline | 0.0 | 119/203 | 4/4 | 22/25 | 0.269488 | 0.266426 | 0.025600 | 0.029218 | 0.044809 | 85.059 | 132.36 |
| decoupled_or_static | 0.0 | 17/203 | 4/4 | 25/25 | 1.737083 | 2.005710 | 0.087187 | 0.063862 | 0.341125 | 30.96 | 117.7 |
| standalone_bypass | 0.0 | 10/203 | 4/4 | 25/25 | 3.028802 | 3.191702 | 0.087187 | 0.063862 | 0.457365 | 35.026 | 117.56 |
| nop | 0.0 | 10/203 | 4/4 | 25/25 | 3.028802 | 3.191702 | 0.087187 | 0.063862 | 0.457365 | 36.914 | 118.38 |
| dev1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.131308 | 0.133892 | 0.012639 | 0.015698 | 0.023719 | 105.232 | 131.98 |
| dev2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.131308 | 0.133892 | 0.012639 | 0.015698 | 0.023719 | 85.983 | 131.46 |
| fresh1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.134782 | 0.135419 | 0.013309 | 0.016118 | 0.024471 | 106.175 | 128.91 |
| fresh2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.134782 | 0.135419 | 0.013309 | 0.016118 | 0.024471 | 83.332 | 131.03 |
| panel2-1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.129732 | 0.126211 | 0.012743 | 0.015668 | 0.023255 | 80.085 | 131.45 |
| panel2-2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.129732 | 0.126211 | 0.012743 | 0.015668 | 0.023255 | 72.34 | 132.23 |
| panel3-1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.133454 | 0.135077 | 0.013063 | 0.016077 | 0.024008 | 79.221 | 131.25 |
| panel3-2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.133454 | 0.135077 | 0.013063 | 0.016077 | 0.024008 | 80.533 | 130.08 |
| panel4-1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.132010 | 0.134079 | 0.012866 | 0.015767 | 0.023294 | 83.368 | 130.74 |
| panel4-2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.132010 | 0.134079 | 0.012866 | 0.015767 | 0.023294 | 71.44 | 130.91 |

The winner, strong and decoupled controls passed all integrity, evaluator unit, replay and invariance checks. Their failure is numerical. The winner also misses the three unchanged Round 1 pooled definitions at their original limits of 0.171 mm, 0.198 mm and 0.0175. Two-way transport and strain have no identical prior comparison. Standalone and untouched have identical non-resource records.

| Regime | Winner displacement mm | Strong displacement mm | Strong failed axes |
|---|---:|---:|---|
| Motion | 0.984439 | 0.144633 | Displacement, Transport |
| Distortion | 0.950137 | 0.377480 | Displacement, Target, Log J, Strain, Transport |
| Resection | 0.923857 | 0.160685 | Displacement, Target, Log J, Strain, Transport |
| Compound | 1.081211 | 0.395153 | Displacement, Target, Log J, Strain, Transport |

## Continuous accuracy locks

Headroom is 100 × (1 − error / ceiling). The fresh column covers 640 new patients, 160 in each regime. Each cohort has equal size. Validation means therefore average the four per-cohort means. The binary reward is checked independently within every 160-patient cohort. Below the table the individual margins show how far particular draws move from the population average. Both complete runs of each population returned identical non-resource records. The 203 checks comprise four integration checks, six direct evaluator tests, six replay and invariance tests, 160 full patient checks, 25 mean ceilings and two cohort resource and safeguard checks.

| Scope | Axis | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Displacement | 0.162 | 0.1313076 | 18.946% | 0.1324942 | 18.213% |
| Pooled | Target | 0.166 | 0.1338917 | 19.342% | 0.1326965 | 20.062% |
| Pooled | Log J | 0.01598 | 0.0126393 | 20.905% | 0.0129953 | 18.678% |
| Pooled | Strain | 0.01942 | 0.0156976 | 19.168% | 0.0159076 | 18.086% |
| Pooled | Transport | 0.02887 | 0.0237190 | 17.842% | 0.0237570 | 17.711% |
| Motion | Displacement | 0.139 | 0.1123765 | 19.154% | 0.1127989 | 18.850% |
| Motion | Target | 0.135 | 0.1065611 | 21.066% | 0.1085697 | 19.578% |
| Motion | Log J | 0.0147 | 0.0116667 | 20.634% | 0.0119996 | 18.370% |
| Motion | Strain | 0.0172 | 0.0138264 | 19.614% | 0.0138684 | 19.370% |
| Motion | Transport | 0.02535 | 0.0208443 | 17.774% | 0.0206443 | 18.563% |
| Distortion | Displacement | 0.182 | 0.1448760 | 20.398% | 0.1485941 | 18.355% |
| Distortion | Target | 0.167 | 0.1372404 | 17.820% | 0.1348241 | 19.267% |
| Distortion | Log J | 0.01795 | 0.0140496 | 21.729% | 0.0144149 | 19.694% |
| Distortion | Strain | 0.022 | 0.0172978 | 21.374% | 0.0179666 | 18.334% |
| Distortion | Transport | 0.0291 | 0.0235639 | 19.025% | 0.0249337 | 14.317% |
| Resection | Displacement | 0.142 | 0.1141713 | 19.598% | 0.1130301 | 20.401% |
| Resection | Target | 0.157 | 0.1319256 | 15.971% | 0.1219974 | 22.295% |
| Resection | Log J | 0.01425 | 0.0111004 | 22.102% | 0.0114955 | 19.330% |
| Resection | Strain | 0.01725 | 0.0138320 | 19.814% | 0.0137561 | 20.255% |
| Resection | Transport | 0.02635 | 0.0216778 | 17.731% | 0.0209963 | 20.318% |
| Compound | Displacement | 0.194 | 0.1538068 | 20.718% | 0.1555537 | 19.818% |
| Compound | Target | 0.206 | 0.1598397 | 22.408% | 0.1653950 | 19.711% |
| Compound | Log J | 0.01752 | 0.0137406 | 21.572% | 0.0140711 | 19.686% |
| Compound | Strain | 0.02242 | 0.0178343 | 20.454% | 0.0180394 | 19.539% |
| Compound | Transport | 0.0357 | 0.0287900 | 19.356% | 0.0284535 | 20.298% |

## Per-seed validation margins

All figures below are percentages. A dagger marks an individual result outside the requested 15–24% band. These variations are reported even when the corresponding cohort passes.

| Scope | Metric | 965129371 | 20495183 | 472021611 | 593725217 |
|---|---|---:|---:|---:|---:|
| Pooled | Displacement | 16.802 | 19.919 | 17.621 | 18.512 |
| Pooled | Target | 18.422 | 23.969 | 18.629 | 19.229 |
| Pooled | Log J | 16.716 | 20.256 | 18.255 | 19.484 |
| Pooled | Strain | 17.002 | 19.323 | 17.213 | 18.808 |
| Pooled | Transport | 15.238 | 19.449 | 16.842 | 19.313 |
| Motion | Displacement | 19.110 | 21.459 | 18.313 | 16.517 |
| Motion | Target | 20.989 | 22.987 | 20.289 | 14.047† |
| Motion | Log J | 17.009 | 21.103 | 17.102 | 18.268 |
| Motion | Strain | 18.705 | 21.305 | 18.610 | 18.860 |
| Motion | Transport | 21.565 | 19.843 | 19.236 | 13.607† |
| Distortion | Displacement | 16.323 | 19.010 | 19.160 | 18.926 |
| Distortion | Target | 17.278 | 21.127 | 20.565 | 18.098 |
| Distortion | Log J | 17.874 | 19.032 | 20.319 | 21.550 |
| Distortion | Strain | 16.707 | 18.450 | 18.618 | 19.560 |
| Distortion | Transport | 10.887† | 13.069† | 17.432 | 15.880 |
| Resection | Displacement | 17.494 | 21.007 | 21.269 | 21.836 |
| Resection | Target | 18.453 | 25.599† | 19.959 | 25.168† |
| Resection | Log J | 13.607† | 20.063 | 23.007 | 20.641 |
| Resection | Strain | 18.186 | 20.407 | 20.666 | 21.760 |
| Resection | Transport | 14.951† | 22.472 | 18.564 | 25.283† |
| Compound | Displacement | 18.949 | 22.586 | 16.834 | 20.902 |
| Compound | Target | 18.040 | 26.045† | 15.351 | 19.409 |
| Compound | Log J | 20.190 | 23.234 | 15.575 | 19.744 |
| Compound | Strain | 19.481 | 22.107 | 16.500 | 20.068 |
| Compound | Transport | 16.926 | 24.439† | 15.766 | 24.063† |


## Individual cohort ranges

| Seed | Accuracy margins | Physical and patient limits | Full passes |
|---|---:|---:|---:|
| 684127 | 15.971–22.408% | 16.991–21.606% | 2/2 |
| 965129371 | 10.887–21.565% | 17.224–23.093% | 2/2 |
| 20495183 | 13.069–26.045% | 16.667–32.646% | 2/2 |
| 472021611 | 15.351–23.007% | 16.667–23.518% | 2/2 |
| 593725217 | 13.607–25.283% | 19.307–24.601% | 2/2 |

## Every-patient exclusions

The determinant floor uses 100 × (1 − floor / observed minimum). The joint patient error is the norm of the maximum absolute coverage error, target RMS and global displacement RMS divided by their respective scales. The single unit-ball constraint applies to every patient. Exact accounting tolerances and strictly positive cell orientation are correctness conditions.

| Extreme | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| max_mag_mm | ≤ 19.2 | 15.93772 | 16.991% | 16 | 16.667% |
| j_min | ≥ 0.45 | 0.5690356 | 20.919% | 0.5791087 | 22.294% |
| j_max | ≤ 2.2 | 1.760551 | 19.975% | 1.736307 | 21.077% |
| round_trip_mm | ≤ 0.038 | 0.02997092 | 21.129% | 0.03048448 | 19.778% |
| patient_risk | ≤ 1.0 | 0.7839399 | 21.606% | 0.827758 | 17.224% |

min_tet_ratio measured 0.5656421 and 0.572418 on dev and validation respectively.

max_cov_err measured 0.02165778 and 0.02712626 on dev and validation respectively.

mass_tot_err measured 1.421085e-14 and 1.421085e-14 on dev and validation respectively.

mass_bin_err measured 0 and 0 on dev and validation respectively.

cov_cons_err measured 0 and 0 on dev and validation respectively.

Across development and the combined validation population, the 25 continuous gates have 14.317% to 22.408% headroom. Individual cohort margins ranged from 10.887% to 26.045%. The per-seed 15–24% goal was missed in 12 of the 100 validation comparisons. The slowest of the ten final oracle runs took 106.175 s in the verifier, giving 5.651× against the 600 s task budget and 5.510× against the 585 s process timeout. These timings are specific to the shared ARM64 host. The independent physics checks in r2/validation/output.log exercise a missed fold, determinant-preserving shear, rigid rotation invariance, clamping, collisions and splitting, four directional derivative comparisons and all 800 truth inverses including the three additional panels in r2/extra_validation/output.log.

## Reproduction

From this private directory run `bash r2/rebuild.sh`. This uses the required tag `bmebench-a-bme-190-npjdigitalme-predict-gbm-a-multice:r2`. Run `bash run2.sh r1_winner original original` and `python3 -B r2/compare.py` to establish historical identity. For the final controls use `bash run2.sh r1_winner r1_winner` and `bash r2/baselines.sh`. Run `bash r2/dev.sh`, `bash r2/recheck.sh`, `bash r2/panels.sh panel2`, `bash r2/panels.sh panel3`, `bash r2/panels.sh panel4` `bash run2.sh check validation` and `bash run2.sh extra extra_validation`. Run `python3 -B r2/verify.py` to check rewards, regime failures, sample counts and replay identities and print every margin exception. The launcher names each container, installs a cleanup trap, uses automatic removal, two CPUs, all four thread caps, 3 GiB memory and no network. Winner replay on the revised suite uses the performance core pool within that quota. Remove the tag with `docker rmi -f bmebench-a-bme-190-npjdigitalme-predict-gbm-a-multice:r2 || true`.

Final logs are in r2 under the run names above. Experimental folders, including preliminary and interim, preserve earlier calibration and diagnostics. A preliminary full winner run was stopped when the reference inverse was corrected. Its partial log is excluded. The private evidence index covers the final code, raw results and controls. The public hash manifest is PUBLIC-HANDOFF.md. Previous B and C reviews concern Round 1.
