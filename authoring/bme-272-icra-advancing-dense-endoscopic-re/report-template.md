# Role A repair and verification

## What changed

The original reference failed two pooled motion checks and seven acquisition regimes. Its color gates also discarded valid diffuse tissue. The archived submission, public contract, independent verifier and report are in calibration/b-review. No C report was present.

* The reference now uses sensor saturation, relative residuals and disagreement of image gradients. A one-sided weight on bright samples depends on other observations of the same ray. No tissue chroma or absolute diffuse luminance interval determines eligibility.
* Coarse image alignment precedes a robust multiscale registration. The pose prior scales are 2.5 mm and 0.07 radians. The joint step is limited by translation, rotation, exposure and field increments. Rotation updates stay on SO(3).
* The full second-degree field includes independent radial, anisotropic and cross terms. The Jacobian and reprojection share the same inverse-depth units. The 40 mm normalization sets numerical units for the coefficients.
* A channel-spread statistic initializes gain. Tracking updates gain and black level separately at every scale. Mapping refines both against matched RGB samples with robust weights before fusing the diffuse estimates. Exact integer frame-zero projection keeps all border pixels available.

## Imaging system

See PROVENANCE.md for the pin, license boundary and equation mapping. The upstream camera model, point cloud, footprint and finite-difference normal operators lift all 588 scored observations per evaluation. The isolated worker follows the engine call order with read-only inputs. The solve script replaces the two starter callbacks while retaining the upstream surface initializer and the normal projection in get_loss. Each fit combines axial depth, point-to-plane incidence and photometric information. A fused map supplies the final registration template. The renderer uses the original quaternion and rigid transform path, computes intersections with oriented Gaussian discs and composites them in depth order in an unseen camera. The fixed operators match the trusted copies byte for byte.

The physical model covers rigid, folded, vascular surfaces, moving glints, radiometric changes, stereo field errors, missing observations, gross errors and correlated noise. The short CPU implementation avoids a separate CUDA rasterizer and large external datasets. This phantom study does not validate clinical use or rapid deformation.

## Calibration and independence

The original Role A phantom is absent from the current task. The independent Role B suite (master seed 20260729) is now development data. The final solver passed its original 34 checks under the original limits before recalibration (runs/repair/devfix.json). Additional development draws informed the ceiling selection. The anonymous public contract now also specifies repeatability tolerance, boundary-only checks and the worker deadline. In the grader only the ten ceilings and the matching contract digest changed. All ceilings decreased. The simulator, public pipeline, worker, scoring arithmetic and physical checks were preserved.

The manifest frozen.sha256 covers the full task and was written before the independent draw {{SEED}}. That seed supplies 84 new scored bursts and three new boundary cases using the same physical forward model. It is injected only in a container-local copy of the grader. Neither solution module receives a seed, regime index or hidden labels. Repeated runs use new containers. The report checks exact equality of the two sets of unrounded regime scores within each pair.

## Results

Each margin is 100 × (1 − error / ceiling). Worst means the maximum of the 12 separate seven-burst means for that metric. The columns headed C4 and Plane give errors from the two strongest controls. Only displayed values are rounded.

| Scope | Error | Limit | Dev | Margin | Fresh | Margin | C4 | Plane |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{{MARGINS}}

{{INTERPRETATION}}

## Execution and discrimination

| Run | Reward | Checks passed | Seconds | Peak MiB | Pooled misses | Regimes missed | Regimes missing ≥2 axes |
|---|---:|---:|---:|---:|---|---:|---:|
{{RUNS}}

Nop leaves both modules untouched. Standalone adds a separate prior-aligned point-splat reconstruction that the engine cannot use. The grader skips numerical evaluation for both. The static implementation fills holes and median-filters the anchor with unchanged odometry. C4 is the byte-identical independent coupled RGB-D LM, glint rejection, affine radiometry and global disparity solver from b-controls/c4_strong. Plane uses the repaired registration and fusion with a three-term planar disparity fit. It permits tilt in both image axes. Its comparison isolates the effect of unresolved spatial curvature. Numerical controls must first pass the interface, physical, repeatability and stability families. No frontier agent trial was run.

Every oracle run cleared all integrity, physical, reversed-order and boundary checks, including proper rotations, identity gauge, translation, RGB and depth ranges and rendered mass. Peak is the container cgroup high-water mark. The 600 s verifier allowance is {{RATIO}}× the slowest oracle verifier time. All manual runs used the authorized ARM64 imaging base, two CPU cores, thread caps of two, 3 GiB memory with no additional swap, no network and zero GPU allocation.

The additional private achromatic regression covers a textured surface extending below 0.07 and above 0.93, moving clipped glints, changing gain and offset, anisotropic disparity and a simultaneous 2 mm and 2.5 degree prior error. It checks numerical gain and offset recovery without chromatic information. The old border projection could drop exact edge rays due to roundoff. With the identity fix the full-image RGB RMSE is 0.000173. See runs/repair/regression.log. The only public smoke checks the interface.

## Reproduction

From the private authoring directory use the commands below. Retain runs/repair/fresh.seed for replication. The seed creation script refuses to overwrite a freeze. The results here are direct Docker runs of the Harbor verifier entrypoint. The archived Role B Harbor results predate the repair.

```bash
bash build.sh
bash run.sh smoke
bash run.sh regression
bash gate.sh dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline planar
python3 report.py
docker rmi -f bmebench-a-bme-272-icra-advancing-dense-endoscopic-re:dev
```
