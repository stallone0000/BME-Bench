# Round 1 Role A verification

## System and task boundary

The upstream operators and source revision are mapped in PROVENANCE.md. The in-memory adapter keeps the centred affine, bidirectional follow-up registration, clipped physical 15 mm target, equal-volume baseline risk ranking, distance fallback and recurrence coverage. The image formation model and the dual coverage audit are synthetic extensions. No training cohort, external model, patient data or dose calculation enters the task.

The baseline masks are committed before registration sees the follow-up. The fixed pipeline compares subsequent masks with copies of that commitment. Different four-packet translations and gains affect the axial T1c and coronal T2 stacks. Opposite phase-encoding offsets bend their apparent coordinates in different directions. The surgical cavity, edema and recurrence remove correspondence evidence. The returned fields describe one shared nominal anatomy. Pulling the recurrence with f measures baseline occupancy. Scattering volume with g measures follow-up burden. Colliding contributions can exceed one voxel. The scorer recomputes every bin independently with flat indices, checks both source totals and all eight coverage entries, and enforces positive signed volume for every tetrahedron as well as full-grid Jacobian and round-trip limits.

The reference fits the reverse displacement, two spatial gains, a differential phase field and both sets of packet translations and gains. A zero-mean constraint on each packet group fixes the common offset ambiguity. Two spectral resolutions share a robust objective with analytic cubic derivatives. A cavity prior and a plane attenuation correction address missing tissue and acquisition dropout. A fixed-point inversion produces f. Both baseline plans use physical distances. Calibration showed the cavity prior alone left a worst coverage error of 0.04757 on development. After adding the plane correction and adjusting the fit, this dropped to 0.035692. The original generator had a private truth sanity assertion at 0.030 mm that rejected a valid 0.03043 mm example. The final generator checks the contracted round-trip limit.

## Replay and controls

The two files under a-controls/r0_winner were reconstructed from the winning session's successful edits. The archived replay used its original environment and grader. All 144 checks passed and the 142 non-resource records were identical to the original Harbor results, including reported per-pair values. The same two files enter the new pipeline without an API shim. The stronger control includes the full packet correction, cavity prior, plane correction, two spatial gains and inverse consistency. It uses a conventional low-order spatial model of the opposing distortion with the constant and first harmonic on each axis and their products. The decoupled control corrects the global alignment from foreground centroids and solves planning exactly. The bypass installs the complete solution in a separate tree and passes its own smoke check. The no-op leaves the starter intact.

| Run | Reward | Checks passed | Regimes failing | Pooled displacement | Target | Log volume | Transport | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 140/200 | 4/4 | 1.108019 | 1.014808 | 0.054686 | 0.190574 | 303.16 |
| strong_competent_baseline | 0.0 | 175/200 | 4/4 | 0.475076 | 0.423050 | 0.041260 | 0.084846 | 101.15 |
| decoupled_or_static | 0.0 | 121/200 | 4/4 | 2.106081 | 1.927328 | 0.049936 | 0.345638 | 27.22 |
| standalone_bypass | 0.0 | 15/200 | 4/4 | 3.086910 | 2.968157 | 0.049936 | 0.514528 | 40.50 |
| nop | 0.0 | 15/200 | 4/4 | 3.086910 | 2.968157 | 0.049936 | 0.514528 | 37.46 |
| dev1 | 1.0 | 200/200 | 0/4 | 0.140317 | 0.162570 | 0.014397 | 0.039668 | 106.80 |
| dev2 | 1.0 | 200/200 | 0/4 | 0.140317 | 0.162570 | 0.014397 | 0.039668 | 117.81 |
| fresh1 | 1.0 | 200/200 | 0/4 | 0.142855 | 0.166877 | 0.014280 | 0.039839 | 98.80 |
| fresh2 | 1.0 | 200/200 | 0/4 | 0.142855 | 0.166877 | 0.014280 | 0.039839 | 119.97 |

Even with the previous pooled displacement, target and log-volume limits of 0.174 mm, 0.175 mm and 0.0189, the winner fails all three unchanged measurements on the new inputs. The transport metric changed, so it is excluded from that comparison.

Both the archived winner and the low-order control passed the file and hook checks, planning edge cases, replay and leakage checks. They each returned all 160 pairs and failed all 16 per-regime ceilings. This isolates a numerical failure under the new acquisition model. The standalone and untouched controls have identical graded behavior because verification imports only the original entry point.

## Accuracy locks

All four errors are pairwise measurements averaged within each group and across the cohort. Every pooled cap is below the mean of the four corresponding local caps. Each local lock can reject a candidate that succeeds on average. The following percentages use 100 × (1 − measured / ceiling). Hard physical, conservation, integrity and resource checks apply separately.

| Scope and error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| pooled_disp_mm | 0.171 | 0.1403170 | 17.94% | 0.1428552 | 16.46% |
| pooled_target_disp_mm | 0.198 | 0.1625700 | 17.89% | 0.1668765 | 15.72% |
| pooled_log_vol | 0.0175 | 0.0143973 | 17.73% | 0.0142805 | 18.40% |
| pooled_rec_transport | 0.0478 | 0.0396683 | 17.01% | 0.0398388 | 16.66% |
| motion_disp_mm | 0.13 | 0.1020736 | 21.48% | 0.1048364 | 19.36% |
| motion_target_disp_mm | 0.139 | 0.1120502 | 19.39% | 0.1162671 | 16.35% |
| motion_log_vol | 0.014 | 0.0110470 | 21.09% | 0.0112081 | 19.94% |
| motion_rec_transport | 0.04 | 0.0337126 | 15.72% | 0.0330775 | 17.31% |
| distortion_disp_mm | 0.186 | 0.1511542 | 18.73% | 0.1562178 | 16.01% |
| distortion_target_disp_mm | 0.191 | 0.1552786 | 18.70% | 0.1574983 | 17.54% |
| distortion_log_vol | 0.019 | 0.0153170 | 19.38% | 0.0156491 | 17.64% |
| distortion_rec_transport | 0.049 | 0.0400036 | 18.36% | 0.0400843 | 18.20% |
| resection_disp_mm | 0.158 | 0.1253584 | 20.66% | 0.1242717 | 21.35% |
| resection_target_disp_mm | 0.204 | 0.1590876 | 22.02% | 0.1630526 | 20.07% |
| resection_log_vol | 0.016 | 0.0128811 | 19.49% | 0.0125298 | 21.69% |
| resection_rec_transport | 0.0455 | 0.0361810 | 20.48% | 0.0375073 | 17.57% |
| compound_disp_mm | 0.226 | 0.1826817 | 19.17% | 0.1860951 | 17.66% |
| compound_target_disp_mm | 0.277 | 0.2238634 | 19.18% | 0.2306881 | 16.72% |
| compound_log_vol | 0.0223 | 0.0183440 | 17.74% | 0.0177349 | 20.47% |
| compound_rec_transport | 0.059 | 0.0487759 | 17.33% | 0.0486861 | 17.48% |

## Hard exclusions and reproducibility

| Per-pair safeguard | Limit | Dev extreme | Fresh extreme |
|---|---:|---:|---:|
| min_j | ≥ 0.45 | 0.54735 | 0.57984 |
| max_j | ≤ 2.25 | 1.8312 | 1.72865 |
| max_abs_disp_mm | ≤ 25 | 20.0 | 20.0 |
| round_trip_mm | ≤ 0.045 | 0.032736 | 0.033058 |
| cov_max_diff | ≤ 0.045 | 0.035692 | 0.027388 |

The four Docker oracle executions reached at most 129.30 MiB process RSS and 119.967 seconds of verifier time, giving 5.00× runtime headroom. Across both suites the 20 continuous ceilings had margins from 15.72% to 22.02%. Every repeated non-resource result was identical within each suite. This is evidence for the frozen seeds and the tested ARM64 host. Timings vary with host load.

The dev seed is 7319462. Calibration also used 20439081. The independent validation master seed 912873641 was run after freezing the reference and ceilings. The private copy r1/fresh.py differs from the installed grader only at that seed. The three sets of 160 patient seeds are disjoint. All fields, anatomy, treatment labels and acquisition errors are generated anew. No validation results were used to set limits. The 160 dev and 160 validation truth maps also passed the independent cell orientation and geometry audit in r1/truth.log. The hard per-pair exclusions retain at least 15% headroom for the oracle on each suite, measured as 1 − observed / upper bound or 1 − lower bound / observed for the determinant floor. A small private regression demonstrates one reversed cell missed by the centred determinant, edge clamping, deposition collisions and eight-way splitting.

## Reproduction

Use bash r1/rebuild.sh from this private directory to rebuild the tagged image. Use bash run.sh oracle dev1 and bash run.sh oracle fresh1 fresh, then repeat with dev2 and fresh2. Each control uses bash run.sh NAME NAME. The archived replay is bash run.sh r0_winner original r0. Each named r1 subdirectory contains results.json, reward.txt and output.log. Calibration logs are exploratory and do not substitute for these runs. Use bash r1/truth.sh and python3 -B verify_r1.py for the independent audits. All containers use --rm, two CPUs, the four requested thread caps, no network, and a 3 GiB memory limit. The temporary tag is bmebench-a-bme-190-npjdigitalme-predict-gbm-a-multice:r1. Remove it after verification.

The task uses the retained Apache licence. The public checks cover one small identity input, shapes and finiteness. The full task anonymity scan and syntax checks are recorded in r1/audit.log. The round-zero B and C reports are historical. Independent Round 1 review remains with Role B.
