# Role A repair verification

The independent Role B control beat the previous reference across all five axes. Both scored 1.0 when replayed with the archived tests and solution in repair/review. The earlier Role B freeze and reports apply to that revision.

## Registration and discrimination

The original contact patterns were almost collinear with the supplied axes. That made axial basis functions unusually effective even though the desired motion was three-dimensional. The 12 phantoms retain their seeds, geometry, five signed contacts per column, six acquisitions, and six families. The revised load perturbation standard deviation is 0.18 per coordinate in relative force units, up from 0.025. Elastic RMS motion is 1.25 and 0.94 mm for the two columns, up from 0.88 and 0.61. Each contact can produce oblique motion. Partial visibility and unlabelled scans make transverse load recovery interact with rigid alignment and phase estimation. A common set of case ceilings replaces the three noise bands. No hidden inputs, seeds or per-case tuning enter the reference.

Engine.cpp assembles upstream tetrahedral stiffness, adds capsule springs, factors the matrix, solves both equilibrium fields and updates upstream closest-triangle barycentric projections at each iteration. ForceModel.cpp represents spatially correlated nodal forces along and transverse to the measured axes, separates rigid motion from self-balanced loads and computes their elastic response. ForceDrivenRegistration.cpp jointly fits the two columns using robust normal residuals with refreshed correspondences. The verifier independently assembles stiffness in SciPy and evaluates local gradients at all six levels and zero. Each mesh supports 256 volume-sampled embedded targets. Independent exhaustive triangle and edge checks verified barycentric reconstruction and nearest distances at the initial geometry for 53,427 observations plus a separate 600-point probe. All 12 truth fields passed with zero metric error. These are simulation tolerances without clinical validation.

The verifier checks fixed sources against hashes and rebuilds in a clean directory. The bypass installs a separate two-state rigid registration program that the clean build ignores. The static control fits one elastic field. The primary strong control is byte-identical to the Role B implementation with 48 axial Gaussian basis functions per column, force and moment balancing, explicit rigid motion and robust joint optimization. Two extra controls use 32 Gaussian vector centres with area weighting and 115 elastic response modes per column respectively.

## ARM64 CPU Docker verification

Run `bash gate.sh verified oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline independent modal smoke`, `bash check-projection.sh >repair/verified/projections.log 2>&1`, `bash truth.sh >repair/verified/truth.log`, `python3 handoff.py` and `python3 report.py`. Reproduce the original failure with `TASK="$PWD/repair/review" bash gate.sh review oracle strong_competent_baseline` from this directory. Each verification uses a fresh offline container with two CPUs and a 3 GiB memory limit. The single public interface smoke passed. Both oracle result records match exactly after excluding timing fields. Raw JSON, wall times including compilation and cgroup peaks are under repair/verified.

| Run | Reward | Cases passed | Families fully passed | Cases failing ≥2 metrics | Pooled misses | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---|---:|---:|
| oracle1 | 1.0 | 12/12 | 6/6 | 0 | none | 26.570 | 841.0 |
| oracle2 | 1.0 | 12/12 | 6/6 | 0 | none | 23.753 | 841.1 |
| nop | 0.0 | 0/12 | 0/6 | 12 | Target, Excursion, Normal, Strain, Tail | 9.505 | 446.6 |
| standalone_bypass | 0.0 | 0/12 | 0/6 | 12 | Target, Excursion, Normal, Strain, Tail | 8.522 | 446.9 |
| decoupled_or_static | 0.0 | 0/12 | 0/6 | 12 | Target, Excursion, Normal, Strain, Tail | 22.173 | 849.7 |
| strong_competent_baseline | 0.0 | 1/12 | 0/6 | 11 | Target, Excursion, Normal, Strain, Tail | 16.640 | 649.9 |
| independent | 0.0 | 8/12 | 2/6 | 1 | Excursion, Strain | 17.688 | 529.3 |
| modal | 0.0 | 0/12 | 0/6 | 11 | Target, Excursion, Normal, Strain, Tail | 24.753 | 849.6 |

The 600 s verifier budget is 22.6× the slower oracle run. All 12 cases, all six families, all five pooled limits and every physical check are mandatory. Discrete gates have no partial credit.

## Calibration

Each cell gives oracle error / limit and 100 × (1 − error/limit). The pooled row and column-wise worst case determine binding margins. All cases use the same ceilings.

| Scope | Target | Excursion | Normal | Strain | Tail |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.1823631 / 0.225 (18.95%) | 0.3932316 / 0.48 (18.08%) | 0.0431840 / 0.053 (18.52%) | 0.0068475 / 0.0084 (18.48%) | 0.4075426 / 0.5 (18.49%) |
| Worst | 0.2343739 / 0.29 (19.18%) | 0.4687219 / 0.58 (19.19%) | 0.0677478 / 0.083 (18.38%) | 0.0100137 / 0.012 (16.55%) | 0.5311504 / 0.65 (18.28%) |
| 0 polar gap | 0.0999876 / 0.29 (65.52%) | 0.2732490 / 0.58 (52.89%) | 0.0236227 / 0.083 (71.54%) | 0.0054267 / 0.012 (54.78%) | 0.2359254 / 0.65 (63.70%) |
| 1 polar gap | 0.1960009 / 0.29 (32.41%) | 0.4687219 / 0.58 (19.19%) | 0.0677478 / 0.083 (18.38%) | 0.0066098 / 0.012 (44.92%) | 0.4297456 / 0.65 (33.89%) |
| 2 opposed contacts | 0.1716016 / 0.29 (40.83%) | 0.3520370 / 0.58 (39.30%) | 0.0421825 / 0.083 (49.18%) | 0.0071431 / 0.012 (40.47%) | 0.3779352 / 0.65 (41.86%) |
| 3 opposed contacts | 0.1923098 / 0.29 (33.69%) | 0.4421105 / 0.58 (23.77%) | 0.0546482 / 0.083 (34.16%) | 0.0067662 / 0.012 (43.61%) | 0.5120825 / 0.65 (21.22%) |
| 4 cluster clutter | 0.1782589 / 0.29 (38.53%) | 0.4296952 / 0.58 (25.91%) | 0.0394191 / 0.083 (52.51%) | 0.0072617 / 0.012 (39.49%) | 0.4262475 / 0.65 (34.42%) |
| 5 cluster clutter | 0.1688290 / 0.29 (41.78%) | 0.3697056 / 0.58 (36.26%) | 0.0464199 / 0.083 (44.07%) | 0.0067100 / 0.012 (44.08%) | 0.3345006 / 0.65 (48.54%) |
| 6 incompressible | 0.1897202 / 0.29 (34.58%) | 0.3831652 / 0.58 (33.94%) | 0.0419919 / 0.083 (49.41%) | 0.0068467 / 0.012 (42.94%) | 0.4029401 / 0.65 (38.01%) |
| 7 incompressible | 0.1900036 / 0.29 (34.48%) | 0.3303664 / 0.58 (43.04%) | 0.0343408 / 0.083 (58.63%) | 0.0064285 / 0.012 (46.43%) | 0.4116774 / 0.65 (36.67%) |
| 8 sparse view | 0.1737875 / 0.29 (40.07%) | 0.4283863 / 0.58 (26.14%) | 0.0417483 / 0.083 (49.70%) | 0.0054663 / 0.012 (54.45%) | 0.3653625 / 0.65 (43.79%) |
| 9 sparse view | 0.2343739 / 0.29 (19.18%) | 0.3919577 / 0.58 (32.42%) | 0.0464681 / 0.083 (44.01%) | 0.0100137 / 0.012 (16.55%) | 0.5311504 / 0.65 (18.28%) |
| 10 unequal noise | 0.2089427 / 0.29 (27.95%) | 0.4464760 / 0.58 (23.02%) | 0.0416598 / 0.083 (49.81%) | 0.0072983 / 0.012 (39.18%) | 0.4747144 / 0.65 (26.97%) |
| 11 unequal noise | 0.1845416 / 0.29 (36.36%) | 0.4029088 / 0.58 (30.53%) | 0.0379590 / 0.083 (54.27%) | 0.0061990 / 0.012 (48.34%) | 0.3882303 / 0.65 (40.27%) |

| Pooled metric | Original oracle | Original Role B | Former limit | Revised oracle | Revised Role B | New limit | Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target | 0.13545212 | 0.11392582 | 0.29 | 0.18236311 | 0.49361859 | 0.225 | 18.95% |
| Excursion | 0.31341091 | 0.25376775 | 0.72 | 0.39323163 | 0.80510774 | 0.48 | 18.08% |
| Normal | 0.04033782 | 0.03312744 | 0.108 | 0.04318400 | 0.08966471 | 0.053 | 18.52% |
| Strain | 0.00562748 | 0.00399198 | 0.0125 | 0.00684749 | 0.01333265 | 0.0084 | 18.48% |
| Tail | 0.30023461 | 0.25730171 | 0.68 | 0.40754265 | 1.04625691 | 0.5 | 18.49% |

| Physical gate | Oracle worst | Required |
|---|---:|---:|
| residual | 1.80789018e-11 | ≤1e-5 |
| interior | 0 | ≤1e-9 |
| det_min | 0.918363607 | ≥0.64 |
| det_max | 1.0598951 | ≤1.36 |
| stretch_min | 0.863038099 | ≥0.58 |
| stretch_max | 1.17533792 | ≤1.42 |

Both fields passed finite and magnitude checks.

## Strong controls

**strong_competent_baseline** pooled errors in table order were 0.49361859, 0.80510774, 0.08966471, 0.01333265, 1.04625691.

- Case 0 missed Target, Strain, Tail
- Case 1 missed Target, Excursion, Normal, Tail
- Case 2 missed Target, Excursion, Normal, Strain, Tail
- Case 3 missed Target, Excursion, Tail
- Case 4 missed Target, Excursion, Normal, Strain, Tail
- Case 5 missed Target, Tail
- Case 6 missed Target, Excursion, Normal, Strain, Tail
- Case 7 missed Target, Excursion, Tail
- Case 8 missed Target, Excursion, Normal, Strain, Tail
- Case 9 missed Target, Excursion, Normal, Strain, Tail
- Case 10 missed Target, Excursion, Normal, Strain, Tail
- Case 11 missed no limits

**independent** pooled errors in table order were 0.21721957, 0.52760878, 0.04800817, 0.00915475, 0.49978061.

- Case 0 missed no limits
- Case 1 missed Excursion
- Case 2 missed no limits
- Case 3 missed Excursion
- Case 4 missed no limits
- Case 5 missed Excursion
- Case 6 missed no limits
- Case 7 missed no limits
- Case 8 missed no limits
- Case 9 missed Strain, Tail
- Case 10 missed no limits
- Case 11 missed no limits

**modal** pooled errors in table order were 0.27446844, 0.70803128, 0.08335578, 0.02195462, 0.66977728.

- Case 0 missed Strain
- Case 1 missed Excursion, Normal, Strain, Tail
- Case 2 missed Excursion, Strain
- Case 3 missed Target, Excursion, Normal, Strain, Tail
- Case 4 missed Excursion, Normal, Strain
- Case 5 missed Target, Excursion, Normal, Strain, Tail
- Case 6 missed Excursion, Strain
- Case 7 missed Excursion, Strain
- Case 8 missed Excursion, Normal, Strain
- Case 9 missed Target, Excursion, Normal, Strain, Tail
- Case 10 missed Excursion, Strain
- Case 11 missed Target, Excursion, Strain, Tail
