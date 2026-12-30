# Round 2 | Role A verification

The archived winner scored 1.0 on Round 1 and 0.0 on Round 2 with the same source files. All five controls failed all four regimes. The final reference passed 203/203 checks twice on development and twice on the independent test. Across the 25 pooled and regime accuracy ceilings, development margins were 15.857–23.287% and the independent cohort achieved 16.607–23.897%. The independent cohort is named testset-1 and testset-2. It uses master seed 2971137266.

Five earlier cohorts named fresh, panel2, panel3, panel4 and confirm informed reference development. They are supplemental stress tests. All passed twice with the final reference. Thirteen of their 125 accuracy margins fell outside 15–24%. The separate worst-patient error limit had 27.415% headroom on the independent test and 11.125–31.998% on the five stress cohorts. The upper extreme occurred on 20495183 and the lower on 1545331978. No mean accuracy ceiling had more than 28% headroom on any of the seven cohorts. The individual results below distinguish passing the benchmark from matching the engineering headroom target.

## System boundary

The solver still edits the two upstream-derived modules for centred physical registration and equal-volume target evaluation. The application interface, initial implementations, fixed pipeline, coverage operator and shape-only smoke are byte-for-byte compatible with Round 1. PROVENANCE.md maps the cached repository and article to these operations. The Apache license is unchanged. All patient anatomy, scanner physics and resource limits are synthetic benchmark choices. There is no network inference, training data, patient advice, delivered-dose simulation or claim about a particular acquisition protocol in the original cohort.

The irreversible decision is the preoperative pair of target masks. The pipeline commits them before longitudinal alignment and compares both subsequent audits to that commitment. The verifier repeats cases with altered follow-up data. Labels stay in nominal coordinates. Each observed stack has four rigid packet poses with zero-sum translations and rotation vectors and four gain perturbations. The opposing phase displacements change both the physical point inside each rotation and the local signal density. Anatomy is sampled at the displaced point. A first-order response then carries signal across adjacent planes, including packet changes, in increasing axial or decreasing coronal order. Skull-strip gaps reset the state. Both exams are available in full to the solver.

Wrong relative alignment can violate the trace-free strain metric even when determinants look correct. Recurrence moves into baseline coordinates and both committed targets move into follow-up coordinates, each under separate occupancy and conservative volume rules. The grader verifies the two adjoint identities for intersection mass, every returned mass bin and total, and every coverage entry. Each case has a joint localization and coverage error budget. Physical exclusions include full-grid determinants, all six signed tetrahedron orientations per cell, displacement magnitude and inverse consistency. The five pooled limits are individually below the corresponding mean local limits. Each local limit can reject a failure concentrated in one cohort.

## Numerical reference and calibration

The reference removes the ordered readout response, fits two stacks with rotational packet parameters, gain drift and one susceptibility field, and evaluates the anatomical map inside the scanner warp. A C++ kernel differentiates the trilinear field composition, cubic intensity interpolation, and the two-neighbour phase derivative. The spectral objective uses two spatial resolutions. It estimates attenuation and ghost replicas between fits. In larger tissue voids the cavity and mapped preoperative core jointly anchor the expansion prior. The final forward field is the inverse of the nominal reverse map. The solver never sees private truth, seeds or regime labels.

Development used seed offset 684127. Additional calibration used 556419, 420785913 and 197231767. A pilot exposed a 0.01114 mm reference inverse residual at an exterior face. The generator now refines unconverged samples with the exact clamped extension. A previous fit on 197231767 failed the new patient check on compound subject 033. The cavity and ghost corrections reduced that subject's target RMS from 0.49949 to 0.28396 mm. The complete repair rerun passed all 203 preliminary checks. Those experimental runs are excluded from the final validation claims.

The first qualification pass on 812953643 earned 1.0 twice, but resection transport had 32.01% slack. This seed joined calibration. The final limits tighten all five resection axes. The case envelope also accounts for displacement across both brains, and extrapolated displacements are bounded in the reference to avoid unconstrained excursions beyond the skull. No candidate output is clipped in the verifier.

The initial holdout after freezing the grader was 965129371. Three additional independent offsets (20495183, 472021611 and 593725217) were fixed together before further testing. The original fixed small-cavity expansion left only 14.32% headroom on distortion transport over these 640 patients. In a paired sensitivity experiment, the reference used an expansion amplitude varying from 0.15 to 0.17 with equivalent cavity radius. All five pooled errors decreased. Across these four comparison cohorts the minimum population margin increased to 16.53%, with the maximum at 22.79%. Both variants had 12 individual cohort margins outside 15–24% in 100 comparisons. The full comparison is in r2/prior_comparison.log.

I adopted the size-dependent prior. On 1545331978 the patient limit failed for compound subject 017 despite passing every mean. Extra iterations alone raised the joint error from 1.129 to 1.138. The large image residual indicated unmodelled signal compression. The final reference retries fits whose robust objective exceeds 0.0005 per sampled point. It uses a bounded phase parameterization and stronger spatial regularization in this fallback. The corrected case scored 0.751 on the joint error. The entire panel was reevaluated.

The final independent test used a new offset of 2971137266, drawn after the last solver change. The other five panels were used in reference selection or diagnostics. All six are reported separately. No grader, cap, generator or public file changed during these comparisons. The final reference was rerun twice per cohort in clean containers. A previous private launcher was edited while executing and reported a shell parsing error on return from Docker. Those development logs were excluded from final verification. The standalone control was repeated with the final reference. The other four controls are independent of solution files. The validation driver changes only the master seed. All patient seeds, including retries, are disjoint across development, calibration and validation. Each cohort contains 40 patients in each of four regimes. Accuracy uses unrounded float64 means. No case is dropped after inference.

## Controls and historical replay

The winner is the pair of source files in a-controls/r1_winner. The extraction script replays the successful workspace edits in the saved trajectory at steps 12, 13, 23, 29, 36, 37, 43, 54, 64, 82 and 85. The archived Docker replay scored 1.0 on all 198 checks. All 197 records other than peak RSS match the original Harbor trial exactly, including the reported metrics for all 160 subjects. The same source hashes enter the hardened pipeline directly. Its joint Gauss–Newton fit estimates translations, receive profiles, phase and surgical-bed parameters, with a constrained inverse. The point-sampling model misses the new pose, density, warp composition and slice history.

The strong control is a complete joint brightness-constancy implementation. It corrects the directional response and estimates full rigid packet rotations, translations, gains, smooth bias, phase and anatomy with robust multiresolution optimization. It uses the common first-order additive approximation to warp composition and lets low-frequency gain account for signal changes. The frozen source and patch are private. The decoupled control uses exact planning and the centred affine with a foreground-centroid correction. The standalone control installs the full reference in a separate tree and passes smoke there. The untouched control leaves every starter byte intact.

| Run | Reward | Checks | Failed regimes | Failed ceilings | Displacement mm | Target mm | Log J | Strain | Transport | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 17/203 | 4/4 | 25/25 | 0.984911 | 0.900900 | 0.057392 | 0.063207 | 0.140825 | 263.271 | 416.02 |
| strong_competent_baseline | 0.0 | 119/203 | 4/4 | 22/25 | 0.269488 | 0.266426 | 0.025600 | 0.029218 | 0.044809 | 85.059 | 132.36 |
| decoupled_or_static | 0.0 | 17/203 | 4/4 | 25/25 | 1.737083 | 2.005710 | 0.087187 | 0.063862 | 0.341125 | 30.96 | 117.7 |
| standalone_bypass | 0.0 | 10/203 | 4/4 | 25/25 | 3.028802 | 3.191702 | 0.087187 | 0.063862 | 0.457365 | 23.235 | 118.12 |
| nop | 0.0 | 10/203 | 4/4 | 25/25 | 3.028802 | 3.191702 | 0.087187 | 0.063862 | 0.457365 | 36.914 | 118.38 |
| dev1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.130904 | 0.132715 | 0.012575 | 0.015642 | 0.023338 | 78.697 | 132.18 |
| dev2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.130904 | 0.132715 | 0.012575 | 0.015642 | 0.023338 | 71.641 | 133.22 |
| fresh1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.134235 | 0.133647 | 0.013226 | 0.016041 | 0.024054 | 75.029 | 132.12 |
| fresh2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.134235 | 0.133647 | 0.013226 | 0.016041 | 0.024054 | 77.433 | 133.23 |
| panel2-1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.129205 | 0.124869 | 0.012639 | 0.015589 | 0.022898 | 84.742 | 132.98 |
| panel2-2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.129205 | 0.124869 | 0.012639 | 0.015589 | 0.022898 | 73.028 | 132.77 |
| panel3-1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.132632 | 0.133607 | 0.012923 | 0.015958 | 0.023472 | 78.809 | 130.44 |
| panel3-2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.132632 | 0.133607 | 0.012923 | 0.015958 | 0.023472 | 71.956 | 130.96 |
| panel4-1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.131432 | 0.132500 | 0.012757 | 0.015684 | 0.022864 | 85.708 | 133.33 |
| panel4-2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.131432 | 0.132500 | 0.012757 | 0.015684 | 0.022864 | 71.003 | 131.95 |
| confirm-1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.133363 | 0.134532 | 0.012712 | 0.015714 | 0.023551 | 80.735 | 132.88 |
| confirm-2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.133363 | 0.134532 | 0.012712 | 0.015714 | 0.023551 | 71.442 | 133.52 |
| testset-1 | 1.0 | 203/203 | 0/4 | 0/25 | 0.131444 | 0.130717 | 0.012886 | 0.015811 | 0.022983 | 80.274 | 133.85 |
| testset-2 | 1.0 | 203/203 | 0/4 | 0/25 | 0.131444 | 0.130717 | 0.012886 | 0.015811 | 0.022983 | 76.916 | 134.81 |

The winner, strong and decoupled controls passed all integrity, evaluator unit, replay and invariance checks. Their failure is numerical. The winner also misses the three unchanged Round 1 pooled definitions at their original limits of 0.171 mm, 0.198 mm and 0.0175. Two-way transport and strain have no identical prior comparison. Standalone and untouched have identical non-resource records.

| Regime | Winner displacement mm | Strong displacement mm | Strong failed axes |
|---|---:|---:|---|
| Motion | 0.984439 | 0.144633 | Displacement, Transport |
| Distortion | 0.950137 | 0.377480 | Displacement, Target, Log J, Strain, Transport |
| Resection | 0.923857 | 0.160685 | Displacement, Target, Log J, Strain, Transport |
| Compound | 1.081211 | 0.395153 | Displacement, Target, Log J, Strain, Transport |

## Continuous accuracy locks

Headroom is 100 × (1 − error / ceiling). The combined column covers all 960 non-development patients in the six panels, 240 per regime. The blind column shows the 160-patient independent confirmation separately. It is also included in the combined column. Each cohort has equal size. Validation means therefore average the six per-cohort means. The binary reward is checked independently within every 160-patient cohort. Below the table the individual margins show how far particular draws move from the population average. Both complete runs of each population returned identical non-resource records. The 203 checks comprise four integration checks, six direct evaluator tests, six replay and invariance tests, 160 full patient checks, 25 mean ceilings and two cohort resource and safeguard checks.

| Scope | Axis | Ceiling | Dev | Margin | Combined | Margin | Blind | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled | Displacement | 0.162 | 0.1309036 | 19.195% | 0.1320517 | 18.487% | 0.1314443 | 18.862% |
| Pooled | Target | 0.166 | 0.1327149 | 20.051% | 0.1316454 | 20.696% | 0.1307172 | 21.255% |
| Pooled | Log J | 0.01598 | 0.0125747 | 21.310% | 0.0128569 | 19.544% | 0.0128857 | 19.363% |
| Pooled | Strain | 0.01942 | 0.0156418 | 19.455% | 0.0157995 | 18.643% | 0.0158112 | 18.583% |
| Pooled | Transport | 0.02887 | 0.0233382 | 19.161% | 0.0233036 | 19.281% | 0.0229826 | 20.393% |
| Motion | Displacement | 0.139 | 0.1116571 | 19.671% | 0.1128502 | 18.813% | 0.1140325 | 17.962% |
| Motion | Target | 0.135 | 0.1035626 | 23.287% | 0.1063265 | 21.240% | 0.1072184 | 20.579% |
| Motion | Log J | 0.0147 | 0.0115202 | 21.631% | 0.0117989 | 19.735% | 0.0117062 | 20.366% |
| Motion | Strain | 0.0172 | 0.0137237 | 20.211% | 0.0137907 | 19.821% | 0.0137902 | 19.825% |
| Motion | Transport | 0.02535 | 0.0198118 | 21.847% | 0.0197137 | 22.234% | 0.0192921 | 23.897% |
| Distortion | Displacement | 0.182 | 0.1439583 | 20.902% | 0.1468483 | 19.314% | 0.1433802 | 21.220% |
| Distortion | Target | 0.167 | 0.1354604 | 18.886% | 0.1315222 | 21.244% | 0.1288491 | 22.845% |
| Distortion | Log J | 0.01795 | 0.0139128 | 22.491% | 0.0141585 | 21.122% | 0.0141350 | 21.254% |
| Distortion | Strain | 0.022 | 0.0171724 | 21.944% | 0.0177677 | 19.238% | 0.0175518 | 20.219% |
| Distortion | Transport | 0.0291 | 0.0230507 | 20.788% | 0.0239680 | 17.636% | 0.0227571 | 21.797% |
| Resection | Displacement | 0.142 | 0.1142613 | 19.534% | 0.1133605 | 20.169% | 0.1162593 | 18.127% |
| Resection | Target | 0.157 | 0.1321051 | 15.857% | 0.1222107 | 22.159% | 0.1257137 | 19.928% |
| Resection | Log J | 0.01425 | 0.0111266 | 21.919% | 0.0115132 | 19.206% | 0.0118835 | 16.607% |
| Resection | Strain | 0.01725 | 0.0138451 | 19.739% | 0.0137600 | 20.232% | 0.0141181 | 18.156% |
| Resection | Transport | 0.02635 | 0.0217014 | 17.642% | 0.0209484 | 20.499% | 0.0213590 | 18.941% |
| Compound | Displacement | 0.194 | 0.1537377 | 20.754% | 0.1551478 | 20.027% | 0.1521051 | 21.595% |
| Compound | Target | 0.206 | 0.1597315 | 22.460% | 0.1665221 | 19.164% | 0.1610878 | 21.802% |
| Compound | Log J | 0.01752 | 0.0137392 | 21.580% | 0.0139569 | 20.337% | 0.0138183 | 21.129% |
| Compound | Strain | 0.02242 | 0.0178258 | 20.492% | 0.0178797 | 20.251% | 0.0177847 | 20.675% |
| Compound | Transport | 0.0357 | 0.0287891 | 19.358% | 0.0285843 | 19.932% | 0.0285220 | 20.106% |

## Per-seed validation margins

All figures below are percentages. A dagger marks an individual result outside the requested 15–24% band. These variations are reported even when the corresponding cohort passes.

| Scope | Metric | 965129371 | 20495183 | 472021611 | 593725217 | 1545331978 | 2971137266 |
|---|---|---:|---:|---:|---:|---:|---:|
| Pooled | Displacement | 17.139 | 20.244 | 18.129 | 18.869 | 17.677 | 18.862 |
| Pooled | Target | 19.490 | 24.778† | 19.514 | 20.180 | 18.957 | 21.255 |
| Pooled | Log J | 17.236 | 20.908 | 19.133 | 20.171 | 20.452 | 19.363 |
| Pooled | Strain | 17.402 | 19.726 | 17.829 | 19.236 | 19.083 | 18.583 |
| Pooled | Transport | 16.683 | 20.687 | 18.696 | 20.804 | 18.422 | 20.393 |
| Motion | Displacement | 19.694 | 21.875 | 18.793 | 16.911 | 17.641 | 17.962 |
| Motion | Target | 23.856 | 25.433† | 22.721 | 16.322 | 18.527 | 20.579 |
| Motion | Log J | 17.960 | 22.231 | 18.249 | 19.097 | 20.509 | 20.366 |
| Motion | Strain | 19.264 | 21.875 | 19.212 | 19.230 | 19.522 | 19.825 |
| Motion | Transport | 25.521† | 24.100† | 23.931 | 17.616 | 18.339 | 23.897 |
| Distortion | Displacement | 16.635 | 19.869 | 19.393 | 19.166 | 19.602 | 21.220 |
| Distortion | Target | 18.386 | 22.259 | 21.970 | 20.013 | 21.992 | 22.845 |
| Distortion | Log J | 18.618 | 20.429 | 20.823 | 22.289 | 23.322 | 21.254 |
| Distortion | Strain | 17.125 | 19.525 | 18.721 | 19.816 | 20.022 | 20.219 |
| Distortion | Transport | 12.577† | 14.018† | 20.187 | 18.822 | 18.413 | 21.797 |
| Resection | Displacement | 17.452 | 20.896 | 21.237 | 21.954 | 21.345 | 18.127 |
| Resection | Target | 18.415 | 25.524† | 19.971 | 25.388† | 23.726 | 19.928 |
| Resection | Log J | 13.614† | 19.950 | 23.009 | 20.815 | 21.239 | 16.607 |
| Resection | Strain | 18.181 | 20.200 | 20.690 | 21.966 | 22.199 | 18.156 |
| Resection | Transport | 15.099 | 22.456 | 18.477 | 25.457† | 22.567 | 18.941 |
| Compound | Displacement | 19.396 | 22.650 | 17.990 | 21.499 | 17.031 | 21.595 |
| Compound | Target | 18.732 | 26.187† | 15.464 | 19.264 | 13.535† | 21.802 |
| Compound | Log J | 20.522 | 23.325 | 17.298 | 20.656 | 19.095 | 21.129 |
| Compound | Strain | 20.029 | 22.169 | 18.054 | 20.860 | 19.721 | 20.675 |
| Compound | Transport | 17.304 | 24.659† | 16.249 | 23.511 | 17.761 | 20.106 |


## Individual cohort ranges

| Seed | Accuracy margins | Physical and patient limits | Full passes |
|---|---:|---:|---:|
| 684127 | 15.857–23.287% | 16.991–21.606% | 2/2 |
| 965129371 | 12.577–25.521% | 17.175–23.093% | 2/2 |
| 20495183 | 14.018–26.187% | 16.667–31.998% | 2/2 |
| 472021611 | 15.464–23.931% | 16.667–23.572% | 2/2 |
| 593725217 | 16.322–25.457% | 19.307–24.983% | 2/2 |
| 1545331978 | 13.535–23.726% | 11.125–23.159% | 2/2 |
| 2971137266 | 16.607–23.897% | 16.667–27.415% | 2/2 |

## Every-patient exclusions

The determinant floor uses 100 × (1 − floor / observed minimum). The joint patient error is the norm of the maximum absolute coverage error, target RMS and global displacement RMS divided by their respective scales. The single unit-ball constraint applies to every patient. Exact accounting tolerances and strictly positive cell orientation are correctness conditions.

| Extreme | Limit | Dev | Margin | Combined | Margin | Blind | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| max_mag_mm | ≤ 19.2 | 15.93772 | 16.991% | 16 | 16.667% | 16 | 16.667% |
| j_min | ≥ 0.45 | 0.5690356 | 20.919% | 0.5564841 | 19.135% | 0.5564841 | 19.135% |
| j_max | ≤ 2.2 | 1.760551 | 19.975% | 1.79877 | 18.238% | 1.79877 | 18.238% |
| round_trip_mm | ≤ 0.038 | 0.02997936 | 21.107% | 0.03118977 | 17.922% | 0.03118977 | 17.922% |
| patient_risk | ≤ 1.0 | 0.7839399 | 21.606% | 0.8887466 | 11.125% | 0.7258527 | 27.415% |

min_tet_ratio measured 0.5656421 and 0.555495 on dev and validation respectively.

max_cov_err measured 0.02165778 and 0.02712626 on dev and validation respectively.

mass_tot_err measured 7.105427e-15 and 1.421085e-14 on dev and validation respectively.

mass_bin_err measured 0 and 0 on dev and validation respectively.

cov_cons_err measured 0 and 0 on dev and validation respectively.

Across development and the combined validation population, the 25 continuous gates have 15.857% to 23.287% headroom. Individual cohort margins ranged from 12.577% to 26.187%. The per-seed 15–24% goal was missed in 13 of the 150 non-development comparisons. The slowest of the fourteen final oracle runs took 85.708 s in the verifier, giving 7.001× against the 600 s task budget and 6.826× against the 585 s process timeout. These timings are specific to the shared ARM64 host. The independent physics checks in r2/validation/output.log exercise a missed fold, determinant-preserving shear, rigid rotation invariance, clamping, collisions and splitting, four directional derivative comparisons and all 1120 truth inverses across r2/validation, r2/extra_validation, r2/confirm_validation and r2/final_validation.

## Reproduction

From this private directory run `bash r2/rebuild.sh`. This uses the required tag `bmebench-a-bme-190-npjdigitalme-predict-gbm-a-multice:r2`. Run `bash run2.sh r1_winner original original` and `python3 -B r2/compare.py` to establish historical identity. For the final controls use `bash run2.sh r1_winner r1_winner` and `bash r2/baselines.sh`. Run `bash r2/dev.sh`, `bash r2/recheck.sh`, `bash r2/panels.sh panel2`, `bash r2/panels.sh panel3`, `bash r2/panels.sh panel4`, `bash r2/panels.sh confirm`, `bash r2/panels.sh testset`, `bash run2.sh patient final_validation`, `bash run2.sh confirm_check confirm_validation`, `bash run2.sh check validation` and `bash run2.sh extra extra_validation`. Run `python3 -B r2/verify.py` to check rewards, regime failures, sample counts and replay identities and print every margin exception. The launcher names each container, installs a cleanup trap, uses automatic removal, two CPUs, all four thread caps, 3 GiB memory and no network. Winner replay on the revised suite uses the performance core pool within that quota. Remove the tag with `docker rmi -f bmebench-a-bme-190-npjdigitalme-predict-gbm-a-multice:r2 || true`.

Final logs are in r2 under the run names above. Experimental folders, including preliminary and interim, preserve earlier calibration and diagnostics. A preliminary full winner run was stopped when the reference inverse was corrected. Its partial log is excluded. The private evidence index covers the final code, raw results and controls. The public hash manifest is PUBLIC-HANDOFF.md. Previous B and C reviews concern Round 1.
