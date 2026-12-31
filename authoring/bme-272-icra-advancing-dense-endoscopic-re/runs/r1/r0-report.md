# Role A repair and verification

## What changed

The original reference failed two pooled motion checks and seven acquisition regimes. Its color gates also discarded valid diffuse tissue. The archived submission, public contract, independent verifier and report are in calibration/b-review. No C report was present.

* The reference now uses sensor saturation, relative residuals and disagreement of image gradients. A one-sided weight on bright samples depends on other observations of the same ray. No tissue chroma or absolute diffuse luminance interval determines eligibility.
* Coarse image alignment precedes a robust multiscale registration. The pose prior scales are 2.5 mm and 0.07 radians. The joint step is limited by translation, rotation, exposure and field increments. Rotation updates stay on SO(3).
* The full second-degree field includes independent radial, anisotropic and cross terms. The Jacobian and reprojection share the same inverse-depth units. The 40 mm normalization sets numerical units for the coefficients.
* A channel-spread statistic initializes gain. Tracking updates gain and black level separately at every scale. Mapping refines both against matched RGB samples with robust weights before fusing the diffuse estimates. Exact integer frame-zero projection keeps all border pixels available.

On the reviewer’s fixed acquisition cases, R02 motion error dropped from 0.3374 mm and 0.4544 degrees to 0.09284 mm and 0.12324 degrees. R04 depth error fell from 0.1028 mm to 0.03237 mm. R06 finished at 0.13987 degrees and 0.004242 RGB RMSE. These comparisons use the same physical fixtures and metric formulas throughout.

## Imaging system

See PROVENANCE.md for the pin, license boundary and equation mapping. The upstream camera model, point cloud, footprint and finite-difference normal operators lift all 588 scored observations per evaluation. The isolated worker follows the engine call order with read-only inputs. The solve script replaces the two starter callbacks while retaining the upstream surface initializer and the normal projection in get_loss. Each fit combines axial depth, point-to-plane incidence and photometric information. A fused map supplies the final registration template. The renderer uses the original quaternion and rigid transform path, computes intersections with oriented Gaussian discs and composites them in depth order in an unseen camera. The fixed operators match the trusted copies byte for byte.

The physical model covers rigid, folded, vascular surfaces, moving glints, radiometric changes, stereo field errors, missing observations, gross errors and correlated noise. The short CPU implementation avoids a separate CUDA rasterizer and large external datasets. This phantom study does not validate clinical use or rapid deformation.

## Calibration and independence

The original Role A phantom generator is absent from the current task. The independent Role B suite (master seed 20260729) is now development data. An intermediate repair passed the original 34 checks before recalibration (runs/repair/devfix.json). The first tightened version then failed one regime on the first held-out draw 4041149824427451828. The correlated stereo regime gave 0.295955 degrees against 0.295. The two failures are retained in calibration/lock1, and that seed became development data.

Fine registration now rotates the lifted template normals into each camera and derives the local axial warp from the tangent plane. This avoids differentiating noisy stereo in the fine solve. A full-resolution pass precedes fusion and the photometric term has more weight. On the previously failing draw, the same regime fell to 0.243946 degrees. All 34 checks passed with the first tightened limits (runs/repair/pilot4041149824427451828.json). The final limits are tighter again and the unrounded results of this draw also clear them. The fixed development draw passed all 34 checks with the revised solver (runs/repair/devplanes.json). The anonymous public contract now also specifies repeatability tolerance, boundary-only checks and the worker deadline. In the grader only the ten ceilings and the matching contract digest changed. All ceilings decreased relative to the initial public contract. The simulator, public pipeline, worker, scoring arithmetic and physical checks were preserved.

The manifest frozen.sha256 covers the full task and was written before the independent draw 6173539201324432410. That seed supplies 84 new scored bursts and three new boundary cases using the same physical forward model. It is injected only in a container-local copy of the grader. Neither solution module receives a seed, regime index or hidden labels. Repeated runs use new containers. The report checks exact equality of the two sets of unrounded regime scores within each pair.

## Results

Each margin is 100 × (1 − error / ceiling). Worst means the maximum of the 12 separate seven-burst means for that metric. The columns headed C4 and Plane give errors from the two strongest controls. Only displayed values are rounded.

| Scope | Error | Limit | Dev | Margin | Fresh | Margin | C4 | Plane |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pooled | Position (mm) | 0.141 | 0.1104684 | 21.65% | 0.1078642 | 23.50% | 0.3914454 | 0.1825073 |
| pooled | Rotation (degrees) | 0.186 | 0.1462131 | 21.39% | 0.1428948 | 23.17% | 0.5546047 | 0.2451201 |
| pooled | Depth (mm) | 0.0468 | 0.0364807 | 22.05% | 0.0366999 | 21.58% | 0.0834743 | 0.0720067 |
| pooled | Normal (degrees) | 1.055 | 0.8372014 | 20.64% | 0.8367043 | 20.69% | 1.5880026 | 1.1101170 |
| pooled | RGB | 0.00515 | 0.0040954 | 20.48% | 0.0041543 | 19.33% | 0.0064428 | 0.0041690 |
| worst | Position (mm) | 0.208 | 0.1611290 | 22.53% | 0.1447188 | 30.42% | 0.8750317 | 0.2593999 |
| worst | Rotation (degrees) | 0.27 | 0.2066834 | 23.45% | 0.1802599 | 33.24% | 1.1723013 | 0.3231509 |
| worst | Depth (mm) | 0.073 | 0.0557903 | 23.57% | 0.0512559 | 29.79% | 0.1415451 | 0.1353526 |
| worst | Normal (degrees) | 1.35 | 1.1378937 | 15.71% | 1.0445330 | 22.63% | 2.2151011 | 1.7485359 |
| worst | RGB | 0.0066 | 0.0055934 | 15.25% | 0.0052103 | 21.06% | 0.0073154 | 0.0056144 |

The five pooled limits bind on the new draw, with 19.33% to 23.50% headroom. All ten development margins are between 15% and 24%. On the new draw the worst-regime checks for position, rotation and depth are looser than the target band. Each regime averages just seven bursts, so maxima can vary across draws. For example, on the earlier failed seed the repaired solver uses 90.35% of the final worst-regime rotation budget. These three checks still apply independently to every regime. The ceilings were kept fixed after the draw to preserve the independent comparison. No claim is made that every random suite falls in that band.

The lowest scored support over the 84 bursts was 0.392789 on development and 0.490728 on the fresh draw against a required minimum of 0.1. All four reversed-order repeats per suite agreed exactly in every output array.

## Execution and discrimination

| Run | Reward | Checks passed | Seconds | Peak MiB | Pooled misses | Regimes missed | Regimes missing ≥2 axes |
|---|---:|---:|---:|---:|---|---:|---:|
| dev1 | 1.0 | 34/34 | 110.279 | 678.3 | none | 0/12 | 0/12 |
| dev2 | 1.0 | 34/34 | 111.148 | 678.8 | none | 0/12 | 0/12 |
| fresh1 | 1.0 | 34/34 | 112.693 | 678.7 | none | 0/12 | 0/12 |
| fresh2 | 1.0 | 34/34 | 108.256 | 679.0 | none | 0/12 | 0/12 |
| nop | 0.0 | 5/24 | 12.761 | 343.0 | starter rejection | — | — |
| standalone_bypass | 0.0 | 5/24 | 8.443 | 342.7 | starter rejection | — | — |
| decoupled_or_static | 0.0 | 17/34 | 37.972 | 656.1 | Position, Rotation, Depth, Normal, RGB | 12/12 | 12/12 |
| strong_competent_baseline | 0.0 | 17/34 | 91.464 | 667.7 | Position, Rotation, Depth, Normal, RGB | 12/12 | 12/12 |
| planar | 0.0 | 25/34 | 121.730 | 678.7 | Position, Rotation, Depth, Normal | 5/12 | 4/12 |

Nop leaves both modules untouched. Standalone adds a separate prior-aligned point-splat reconstruction that the engine cannot use. The grader skips numerical evaluation for both. The static implementation fills holes and median-filters and smooths the anchor with unchanged odometry. C4 is the byte-identical independent coupled RGB-D LM, glint rejection, affine radiometry and global disparity solver from b-controls/c4_strong. Plane uses the repaired registration and fusion with a three-term planar disparity fit. It permits tilt in both image axes. Its comparison isolates the effect of unresolved spatial curvature. Numerical controls must first pass the interface, physical, repeatability and stability families. No frontier agent trial was run.

Every oracle run cleared all integrity, physical, reversed-order and boundary checks, including proper rotations, identity gauge, translation, RGB and depth ranges and rendered mass. Peak is the container cgroup high-water mark. The 600 s verifier allowance is 5.32× the slowest oracle verifier time. All manual runs used the authorized ARM64 imaging base, two CPU cores, thread caps of two, 3 GiB memory with no additional swap, no network and zero GPU allocation.

The additional private achromatic regression covers a textured surface extending below 0.07 and above 0.93, moving clipped glints, changing gain and offset, anisotropic disparity and a simultaneous 2 mm and 2.5 degree prior error. It checks numerical gain and offset recovery without chromatic information. The old border projection could drop exact edge rays due to roundoff. With the identity fix the full-image RGB RMSE is 0.000107. Maximum gain and black-level errors are 0.000069 and 0.000056 or less. See runs/repair/regression.log. The only public smoke checks the interface.

The independent geometry check reconstructed rays with the inverse intrinsics and checked point, normal, footprint and inspection-pose conventions in all 87 held-out bursts. Clean depth spanned 21.8221 to 58.7722 mm. Minimum clean support was 0.41664. Rendering the first truth against itself gave zero position, depth and color error with angular roundoff below 0.000001 degrees. See runs/repair/geometry.log.

## Reproduction

From the private authoring directory use the commands below. Retain runs/repair/fresh.seed for replication. The seed creation script refuses to overwrite a freeze. The results here are direct Docker runs of the Harbor verifier entrypoint. The archived Role B Harbor results predate the repair.

```bash
bash build.sh
bash run.sh smoke
bash run.sh regression
bash run.sh geometry "$(cat runs/repair/fresh.seed)"
bash gate.sh dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline planar
python3 report.py
docker rmi -f bmebench-a-bme-272-icra-advancing-dense-endoscopic-re:dev
```
