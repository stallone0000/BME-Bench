# Independent verification after repair

**Needs Role A repair.** A full classical Lucas–Kanade solver passed every check twice. The previous winner failed. The thresholds and fixtures remained fixed throughout the comparison.

## Public review and design

All 11 public hashes matched. No identifying metadata or internal paths were found in the public build, manifest or instructions. The imaging GPU arm64 base inherits root and the compose file requests one GPU. The immutable decoder integrates residual velocities by scaling and squaring and composes pull fields after native two-head CUDA matching. The deployment and scoring rules were unambiguous.

The new suite was written without opening the solution or the prior verifier. The previous status identified the archived winner. The original suite is preserved under `b-controls/round0`. The new freeze manifest is `b-controls/independent.freeze`.

Seeded material textures and compartments undergo smooth displacements with numerically inverted maps. The generator checks inverse residuals below 1e-7 voxel. It uses 16 pairs with equal weight. Each two-pair regime contributes 12.5% to each mean and each singleton 6.25%. All maxima and topology checks are mandatory.

Brain pairs cover cortical twist (2), ventricular dilation (2), intensity bias (2), thick slices (1) and ghosting (1). Abdominal pairs cover liver excursion (2), renal shear (2), streak artefacts (2), a 16-slice crop (1) and a focal lesion with width 56 (1). Spacing spans 0.8 to 2.2 mm.

Only image arrays and pitches are passed to the isolated worker. Each fresh run checks three source hashes, all 13 native launches per pair, tensor checks and the decoder’s three zero-mode audits. Malformed outputs and nonfinite values fail. No invalid scan input is required by the contract. The parent reduces float64 errors over pooled directions, computes interior tissue and six-neighbor masks from truth, checks full-grid determinants and uses border-replicated trilinear round trips. Bending gives equal weight to each axis and direction. The 23 checks comprise 16 pairs, five means, execution and memory. Early rejection records one failed execution case.

## Native Harbor 0.28.0 on GB10

| Agent | Reward | Verify s | Job s | Exceptions |
|---|---:|---:|---:|---:|
| oracle | 1.0 | 6.033366 | 20.089387 | 0 |
| nop | 0.0 | 3.776053 | 17.949868 | 0 |

600 s allows 99.45 times the oracle verification duration. The 575 s grading and 510 s worker caps both exceed the entire measured verifier time. Peak CUDA reservation was 660602880 bytes (69.24% spare). Combined peak was 2109665280 bytes (34.51% spare). Minimum oracle determinant was 0.51575326.

Harbor job folders are in `synth/b-verify-jobs` under the task ID with oracle and nop suffixes. Harbor logged a host-side cost-map fallback. The verifier has no network dependency. Private Docker controls ran with networking disabled.

## Discrimination

| Run | Passed | Failed | Reward | Failed acquisition regimes |
|---|---:|---:|---:|---:|
| oracle | 23 | 0 | 1.0 | 0 |
| nop | 0 | 1 | 0.0 | unscored |
| standalone-bypass | 0 | 1 | 0.0 | unscored |
| naive | 2 | 21 | 0.0 | 10 |
| strong-competent-baseline | 5 | 18 | 0.0 | 10 |
| strong-refined | 6 | 17 | 0.0 | 9 |
| classical-lk | 23 | 0 | 1.0 | 0 |
| lk-repeat | 23 | 0 | 1.0 | 0 |

The untouched starter raised its projection exception. A standalone center-of-mass replacement failed decoder integrity. The naive control smooths the first head only. Both older symmetric optical-flow controls use patch matching and cycle correction. The archived winner strong-refined failed tissue and interface means.

The new classical-lk control uses the archived patch projection, robust residual weights, damped 3×3 local normal equations with a two-head prior, smoothing, bidirectional symmetrization and cycle correction. It uses only the supplied module arguments. Both runs used fresh containers. Reproduce from the authoring directory with `bash b-controls/run.sh independent/classical-lk independent/lk-repeat`.

## Continuous limits

Headroom is the unused fraction of the limit. Each maximum is the worst of 16 pairs.

| Metric | Oracle | Classical LK | Archived winner | Limit | Oracle headroom |
|---|---:|---:|---:|---:|---:|
| tissue mean | 0.1089088971 | 0.1070803315 | 0.4127346855 | 0.19 | 42.68% |
| tissue max | 0.1730276373 | 0.1880793081 | 0.6264714004 | 0.3 | 42.32% |
| interface mean | 0.1642343599 | 0.1646912132 | 0.7131811286 | 0.32 | 48.68% |
| interface max | 0.2550556962 | 0.3029137134 | 1.1461076877 | 0.49 | 47.95% |
| volume mean | 0.0237394817 | 0.0255196148 | 0.0379269561 | 0.046 | 48.39% |
| volume max | 0.0403095900 | 0.0511045277 | 0.0607100447 | 0.068 | 40.72% |
| roundtrip mean | 0.0038143623 | 0.0038815052 | 0.0043304041 | 0.0072 | 47.02% |
| roundtrip max | 0.0061564353 | 0.0075887092 | 0.0067857580 | 0.0125 | 50.75% |
| bending mean | 0.0100568402 | 0.0089728710 | 0.0090279057 | 0.0185 | 45.64% |
| bending max | 0.0165634217 | 0.0138916149 | 0.0125480268 | 0.026 | 36.29% |

All oracle margins exceed 15% and are wider than the preferred 15–24% range. The classical solver matches or beats several oracle scores. Worst-pair volume change and round trip show the clearest separation. Validate any revised limits on independent pairs. Recalibrate the acquisition and motion difficulty against this solver before release.
