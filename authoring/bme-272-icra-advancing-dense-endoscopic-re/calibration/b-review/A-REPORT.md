# Role A engineering record

## Scope and fit

The benchmark tests local reconstruction of a rigid patch under an endoscope. It isolates the short-window geometric estimation and mapping problem in the paper. In each of 12 acquisition conditions there are seven independently drawn bursts of seven 48×64 synchronized views. Each complete evaluation feeds 588 RGB-D images through the supplied camera pipeline. Position and angle are scored in the first camera gauge. The map is inspected under a withheld calibrated camera. Color, normal and depth errors are measured after rendering, so a smooth depth surface can lose fold detail and a sharp map with mismatched exposures can still fail.

The tissue patch is a metric surface in a larger pinhole ray chart. It carries undulating folds, localized bumps and diffuse vascular contrast. A moving pinhole camera reprojects its rays into this chart with iterative depth sampling. The clean map stays in the parent. The simulated stereo sensor has curved and oblique disparity errors, correlated axial noise, dropout, disparity outliers and spatial occlusions. Highlights move separately from the diffuse texture. Exposure and the severity of measurement errors change over time. This is a controlled phantom experiment. It offers no validation on patients, rapidly deforming anatomy or full-length procedures.

## Execution path

The supplied Python camera and geometry functions derive from the pinned implementation listed in PROVENANCE.md. Its ray construction and central differences compute physical normals, point clouds and projective scales. These are the only frame inputs to the two submission stages alongside intrinsics and odometry. Both stages must be changed. The reference calls the surface initializer to unpack observations and the point-to-plane residual operator to project unit axial perturbations onto the reference normals. It uses robust joint rigid registration with photometric and geometric Jacobians at several scales, including exposure and low-order disparity nuisance variables. It fuses the observations, updates registration against the new surface and reprojects again for robust radiance and geometry estimation. Reflection rejection, gain anchoring by chromatic contrast, per-view radiometric correction and curvature compensation help preserve fine structure.

The verifier separately lifts the submitted map and the hidden clean surface and applies the upstream quaternion and rigid frame transform to each. Ray intersections with finite tangent discs, depth ordering, transmittance and normalized rendering are evaluated on CPU. The scorer cannot be supplied pre-rendered answers or an independent executable. It checks fixed module bytes, copies only the two candidate files alongside the fixed engine and operators, and exchanges numeric arrays with a separate unprivileged worker. Integration and finite-value checks precede metric decisions. The exact first pose, proper rotations, metric and radiometric ranges, and a minimum rendered coverage at every evaluated pixel are hard requirements. Process separation supports reproducibility. It does not establish security against hostile code.

## Difficulty and controls

During calibration a scalar offset tracker produced plausible maps but poor motion. The stronger control estimates a full affine depth-error plane per view. It runs coarse-to-fine robust direct registration, normal-projected and axial geometry, analytic six-degree pose increments, prior regularization, per-view brightness fitting and masked multi-view consensus. It refits against a fused map before the final reconstruction. This solver passed early permissive pilot bounds. The final sensor includes spatial curvature in inverse depth, which a planar axial correction cannot absorb without moving the camera or distorting folds. The strong control still uses every channel and returns complete valid reconstructions. Its final rejection is numerical.

The untouched workspace and the separate prior-aligned point-splat executable both fail the required module integration check. The static control implements both interfaces, accepts coarse odometry, fills missing anchor depth and applies a median filter. All controls live in a-controls. No hidden labels, test identifiers, random seeds or trajectory schedules are embedded in the solution. The mechanical controls measure discrimination. No frontier-agent trial was run.

The first independent four-burst pilot passed but had only 2.97% worst rotation headroom. The reference now uses symmetric image gradients, contrast-based exposure constraints and radiometric offset correction across views. Each regime grew to seven bursts. The earlier independent seed became a development pilot. The final independent draw is separate. Earlier receipts are in calibration/four and the seven-burst pilots in runs/seven*.log.

## Calibration and geometry audit

The seven-burst reference passed the independent draw on its first run. Before the last tightening, the two worst motion margins on the independent data were 24.23% and 24.63%. The ceilings were then tightened from 0.274 to 0.270 mm and from 0.320 to 0.310 degrees. No limit was relaxed. The same independent sample was reused for the final pairs, so it was unseen by the estimator design but had already informed this tightening. The achromatic flat smoke exposed a zero chromatic gain edge case. Both estimators now retain unit gain when color contrast vanishes. The audit checks that the final and pre-tightening numerical results match exactly on both cohorts.

The independent geometry check in a-controls/check_geometry.py ran on all 168 bursts. It reconstructed rays with a NumPy inverse and checked the point field, normal orientation, squared footprint, finite inputs, gauge, depth range and support. Clean depth spanned 31.7558–48.5727 mm. The minimum clean support exceeded 0.517. Scoring the truth in each suite gave zero position, depth and RGB error and less than 3e−7 degrees of angular roundoff. The standalone control also produced finite packets when invoked outside the integration gate. Its median can encounter unobserved cells, which are filled before return. See runs/geometry.log and runs/final/solved_smoke.log.

## ARM64 verification

From the authoring directory run `bash build.sh`, `bash gate.sh smoke dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline`, then `python3 report.py` and `python3 check_blind.py` with the two additional receipts described at the end. The same gate supports running the groups separately. The build uses the authorized ARM64 imaging base with no installs and no network. For these small arrays CPU execution suffices, with no GPU request and zero device allocation. Each measurement uses a fresh disposable container under the assigned dev tag, a 3 GiB memory cap including swap, two CPU cores, thread limits of two and no network. The image contains neither tests nor solutions. Its build log is runs/build.log. The dev tag is `bmebench-a-bme-272-icra-advancing-dense-endoscopic-re:dev`. Final receipts in runs/final include the cgroup memory high-water mark. The smoke is an interface check only.

| Run | Reward | Seconds | Peak MiB | Pooled axes missed | Regime checks missed | Regimes with ≥2 misses |
|---|---:|---:|---:|---|---:|---:|
| dev1 | 1.0 | 62 | 637.7 | none | 0/60 | 0/12 |
| dev2 | 1.0 | 59 | 638.5 | none | 0/60 | 0/12 |
| fresh1 | 1.0 | 50 | 637.8 | none | 0/60 | 0/12 |
| fresh2 | 1.0 | 51 | 638.5 | none | 0/60 | 0/12 |
| nop | 0.0 | 3 | 307.1 | rejected at integration check | — | — |
| standalone_bypass | 0.0 | 4 | 306.7 | rejected at integration check | — | — |
| decoupled_or_static | 0.0 | 18 | 620.3 | Position, Rotation, Depth, Normal, RGB | 60/60 | 12/12 |
| strong_competent_baseline | 0.0 | 92 | 635.6 | Position, Rotation, Depth, RGB | 25/60 | 9/12 |

Times are integer shell seconds including installation. Allowing another second for rounding, the 600 s verifier budget gives at least 9.52× headroom. The same full-precision regime scores recurred for both pairs. The development seed was 272450 and the frozen independent seed was 671632740.

## Quantitative checks

Margins are 100 × (1 − error / ceiling). The worst row for an axis is the maximum of its 12 arithmetic regime means. It can come from a different regime for each metric. The same ceiling applies separately to each regime. Binary checks have no percentage margin. The independent audit recomputed all 65 decisions per scored run from the individual rows.

| Scope | Axis | Ceiling | Dev | Margin | Independent | Margin | Static | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pooled | Position (mm) | 0.218 | 0.1701804 | 21.94% | 0.1704049 | 21.83% | 0.5987949 | 0.3242925 |
| pooled | Rotation (deg) | 0.268 | 0.2087708 | 22.10% | 0.2097184 | 21.75% | 0.9285183 | 0.4155510 |
| pooled | Depth (mm) | 0.109 | 0.0860950 | 21.01% | 0.0869654 | 20.22% | 0.5282029 | 0.1307101 |
| pooled | Normal (deg) | 3.0 | 2.3796476 | 20.68% | 2.3853045 | 20.49% | 9.8875144 | 2.9113194 |
| pooled | RGB | 0.0089 | 0.0070449 | 20.84% | 0.0071575 | 19.58% | 0.0900151 | 0.0097698 |
| worst | Position (mm) | 0.27 | 0.2087023 | 22.70% | 0.2076164 | 23.11% | 0.7451106 | 0.5043213 |
| worst | Rotation (deg) | 0.31 | 0.2437676 | 21.37% | 0.2411894 | 22.20% | 1.0991475 | 0.5992903 |
| worst | Depth (mm) | 0.134 | 0.1064640 | 20.55% | 0.1109130 | 17.23% | 0.6997579 | 0.1510411 |
| worst | Normal (deg) | 3.9 | 3.0962618 | 20.61% | 3.1743357 | 18.61% | 13.9718148 | 3.6216672 |
| worst | RGB | 0.0113 | 0.0086071 | 23.83% | 0.0090332 | 20.06% | 0.1251783 | 0.0129849 |

## Regime check of the strong control

The last column counts distinct ceilings exceeded within that regime. All values are unaligned and in the units above. The raw scores in runs/final/ also retain every oracle and static row.

| Acquisition | Position | Rotation | Depth | Normal | Color | Failed |
|---|---:|---:|---:|---:|---:|---:|
| nominal sweep | 0.3064834 | 0.3840133 | 0.1159864 | 2.7010010 | 0.0094947 | 2 |
| steep folds | 0.3822909 | 0.4753120 | 0.1510411 | 3.0221568 | 0.0087027 | 3 |
| weak tissue texture | 0.5043213 | 0.5992903 | 0.1239936 | 2.5726390 | 0.0110413 | 2 |
| fast excursion | 0.2993872 | 0.3798122 | 0.1174547 | 2.6453531 | 0.0091532 | 2 |
| depth dropout | 0.2332986 | 0.3075093 | 0.1393173 | 3.0548676 | 0.0089284 | 1 |
| moving glints | 0.4076231 | 0.5225317 | 0.1170726 | 2.7105781 | 0.0129849 | 3 |
| high stereo noise | 0.2693801 | 0.3716537 | 0.1422109 | 3.6216672 | 0.0093156 | 2 |
| offset drift | 0.2669170 | 0.3518092 | 0.1225980 | 2.7857209 | 0.0091506 | 1 |
| oblique calibration | 0.3526022 | 0.4562773 | 0.1272775 | 2.7495186 | 0.0084750 | 2 |
| exposure swings | 0.2660100 | 0.3397279 | 0.1230219 | 2.6865220 | 0.0100465 | 1 |
| flying pixels | 0.2718646 | 0.3617348 | 0.1422297 | 3.2332742 | 0.0090778 | 3 |
| mixed stress | 0.3313315 | 0.4369403 | 0.1463171 | 3.1525342 | 0.0108667 | 3 |

## Post-freeze independent replication

The entire task tree was SHA-256 frozen in frozen.sha256 before drawing a further independent seed (746709633). Both additional runs earned 1.0 with identical unrounded rows. The measurements were 56 s at 639.0 MiB and 47 s at 639.7 MiB. All hashes verified after both runs. To repeat the pair, run `bash run.sh oracle "$(cat blind.seed)"` twice from the authoring directory. Receipts are runs/final/blind1.log and runs/final/blind2.log.

| Axis | Pooled | Margin | Worst | Margin |
|---|---:|---:|---:|---:|
| Position (mm) | 0.1701189 | 21.96% | 0.2100831 | 22.19% |
| Rotation (deg) | 0.2071556 | 22.70% | 0.2533944 | 18.26% |
| Depth (mm) | 0.0864612 | 20.68% | 0.0998422 | 25.49% |
| Normal (deg) | 2.3915282 | 20.28% | 3.2077921 | 17.75% |
| RGB | 0.0069302 | 22.13% | 0.0092356 | 18.27% |
