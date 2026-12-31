# Role A engineering report

## Scope and execution

The task measures causal pose and deformable mapping for a short-baseline endoscope viewing a clamped tissue phantom. The prefetched paper and exact implementation are linked privately. PROVENANCE.md records the section and file mapping. The target is the geometric back end, starting with the correspondence and stereo depth products. This makes it possible to run the genuine sparse Gaussian center and pose operators on ARM64 CPU, with no pretrained checkpoints, CUDA rasterizer, clinical imagery, external services or training. This checks a subsystem. It cannot establish full video reconstruction quality or patient safety.

There are 12 crossed camera and kinematic conditions. Each has 24 independently seeded 18-keyframe episodes, totaling 5,184 causal commitments. The two-dimensional lattice is embedded on a tilted, curved 3D patch. Tissue moves under smooth clamped respiratory, shear and localized traction/indentation fields. A moving tool obscures some of the most deformed material. A calibrated pinhole stereo model produces metric samples with correlated rectification drift in disparity, missing depth, high-confidence contamination, changing visibility and tracking noise. Geometry and errors are generated before scoring, independently of estimates. The analytic kinematic phantom makes no constitutive material or clinical claim.

|Camera family|Absent prior|0.6 mm noise|6 mm noise|
|---|---:|---:|---:|
|Lateral with slow starts|0|8|4|
|Axial|9|6|1|
|Roll|5|2|10|
|Combined translation and rotation|3|11|7|

Numbers are regime IDs. Both noisy settings also include approximately 0.6 degree rotation noise and intermittent missing poses. Each regime has its own load strengths, dropout, localization noise, instrument size, disparity noise and distortion. Track motion alone cannot distinguish rigid drift from local tissue flow. The known clamped rim gives a physical reference even without kinematics.

## Integration and reference

Private audit.py verified the snapshot symlinks and Git SHA, compared pose_utils.py byte for byte, and checked the parsed function bodies of the circular statistic, rigid fit, sparse interpolation and deformed center readout against the original. See final-runs/audit.txt.

The child receives only one observation at a time on a binary pipe. The verifier waits for that frame's twist and sparse control tensor before sending the next one. It imports only checked engine files from the staged directory. The isolated estimation process uses a new pair of solver instances per episode. Every scored pose goes through the upstream exponential and composition. Every dense surface goes through the upstream neighborhood lookup and normalized interpolation. The verifier reconstructs both independently of the child state. No final trajectory file is consumed.

The reference edits the two submitted modules in place. It compares rigid initialization candidates including the upstream SVD alignment, uses redescending reprojection weights on the clamped boundary, and uses compensated motion with circular flow statistics to handle holds. It fits smooth clamped angular and axial modes and jointly estimates a disparity bias plane with the nonlinear depth change. The corrected rays pass through the adapted upstream world lift. An inverse fit of the actual sparse interpolation matrix includes an edge term to balance position and local stretch. This is a causal geometric adaptation of the paper. The objective includes errors on withheld projections so reproducing measured visible positions cannot satisfy all five limits.

The oracle uses no seed, true camera, regime ID, latent displacement, generator parameters for individual cases or future samples. Development testing rejected an additional depth acceleration penalty because it smoothed over load changes. A calibration run with 16 episodes showed variability in the camera maximum between seeds. Increasing the count to 24 reduced that variability. The final independent seed was drawn after setting the limits. Reported timings and rewards use the final image only.

## Negative controls

* nop leaves the workspace unchanged.
* standalone_bypass installs and exercises an independent robust camera fit and thin-plate surface estimator, exporting its own trajectory. The submitted integration points remain untouched.
* decoupled_or_static uses the full reference camera estimator with a rigid reference map.
* strong_competent_baseline shares the full pose estimator. It estimates a robust border disparity plane, separately reconstructs optical displacements and metric depth with coarse-to-fine vector IRLS on clamped bilinear lattices, uses a squared Laplacian bending penalty, rejects outlying observations, lifts corrected tracks to world coordinates and performs regularized inversion of the actual sparse decoder. This is a full classical registration control. All scores come from running the control through the same verifier.

Each control has an executable solve.sh in a-controls. The strongest control tests whether an estimator that already solves the trajectory can still fail on the observation and surface model. A model-agent trial remains outside this authoring check.

## Repeated clean runs

The dev seed is 85127. The independent stress seed is 919649218. Only the master seed in a private copy of verify.py changes. Each pair matched on all 60 regime values at full printed precision, pooled values, maxima, validity extrema and reward. Timing and memory are diagnostic.

|Run|Reward|Verifier seconds|600 s / elapsed|Container peak MiB|
|---|---:|---:|---:|---:|
|dev1|1.0|99.082|6.06×|628.14|
|dev2|1.0|92.339|6.50×|627.75|
|fresh1|1.0|84.946|7.06×|625.43|
|fresh2|1.0|86.634|6.93×|626.32|
|nop|0.0|28.777|20.85×|614.68|
|standalone_bypass|0.0|29.094|20.62×|614.77|
|decoupled_or_static|0.0|43.556|13.78×|615.69|
|strong_competent_baseline|0.0|166.274|3.61×|624.98|

## Quantitative limits

All five errors are minimized. Headroom is 100 × (limit − measured) / limit. For the regime lock the measured value is the maximum across all twelve regimes on that axis.

|Lock|Axis|Limit|Dev|Margin|Fresh|Margin|
|---|---|---:|---:|---:|---:|---:|
|Pooled|Center (mm)|0.097|0.07975474|17.78%|0.07697541|20.64%|
|Pooled|Angle (deg)|0.075|0.06202744|17.30%|0.06034715|19.54%|
|Pooled|Surface (mm)|0.143|0.11629258|18.68%|0.11437832|20.02%|
|Pooled|Overlay (px)|0.183|0.14876384|18.71%|0.14834758|18.94%|
|Pooled|Stretch|0.014|0.01141668|18.45%|0.01133430|19.04%|
|Maximum|Center (mm)|0.1165|0.09662778|17.06%|0.09065553|22.18%|
|Maximum|Angle (deg)|0.0895|0.07412611|17.18%|0.07004110|21.74%|
|Maximum|Surface (mm)|0.169|0.13766649|18.54%|0.13382262|20.82%|
|Maximum|Overlay (px)|0.215|0.17569368|18.28%|0.17710292|17.63%|
|Maximum|Stretch|0.0155|0.01260811|18.66%|0.01218054|21.42%|

Hard geometry and interface checks are binary and require zero violations. All oracle frames passed dimensions, finiteness, pose composition, control bounds, positive depth range and both triangle orientations. There is no percentage allowance for invalid frames.

|Run|max rotation rad ≤0.25|max translation twist mm ≤12|max absolute control mm ≤18|min Z mm ≥20|max Z mm ≤120|min signed determinant mm² >0|
|---|---:|---:|---:|---:|---:|---:|
|dev1|0.03143212|1.35452908|5.88381624|51.94236438|86.66453203|1.37234936|
|fresh1|0.03160419|1.35591534|6.44202854|51.29909509|86.29642652|1.35633087|

## Control results

|Control|Center|Angle|Surface|Overlay|Stretch|Pooled misses|Regimes missing ≥2 caps|Reward|
|---|---:|---:|---:|---:|---:|---|---:|---:|
|nop|2.45603965|2.91371968|0.85912485|17.26676416|0.03433052|Center (mm), Angle (deg), Surface (mm), Overlay (px), Stretch|12|0.0|
|standalone_bypass|2.45603965|2.91371968|0.85912485|17.26676416|0.03433052|Center (mm), Angle (deg), Surface (mm), Overlay (px), Stretch|12|0.0|
|decoupled_or_static|0.07975474|0.06202744|0.85912485|3.19317330|0.03433052|Surface (mm), Overlay (px), Stretch|12|0.0|
|strong_competent_baseline|0.07975474|0.06202744|0.19254624|0.40157378|0.01486250|Surface (mm), Overlay (px), Stretch|10|0.0|

The two-scale control used the reference camera module. Its map alone must account for the gap. The table gives all regime errors, with the miss list computed against the individual regime limits.

|Regime|Center|Angle|Surface|Overlay|Stretch|Misses|
|---|---:|---:|---:|---:|---:|---|
|0|0.07502322|0.05682719|0.15028579|0.27235538|0.01247716|Overlay (px)|
|1|0.07959132|0.06164256|0.16080664|0.27279603|0.01248613|Overlay (px)|
|2|0.07971593|0.06324964|0.20662805|0.45119222|0.01629002|Surface (mm), Overlay (px), Stretch|
|3|0.07614228|0.05923303|0.17260861|0.29310393|0.01318265|Surface (mm), Overlay (px)|
|4|0.08768641|0.06654971|0.21245514|0.54843303|0.01640743|Surface (mm), Overlay (px), Stretch|
|5|0.07210968|0.05658037|0.17846261|0.24249538|0.01346545|Surface (mm), Overlay (px)|
|6|0.09244222|0.07203862|0.21499240|0.47568642|0.01626980|Surface (mm), Overlay (px), Stretch|
|7|0.07262419|0.05768191|0.19360207|0.43414252|0.01488587|Surface (mm), Overlay (px)|
|8|0.09662778|0.07412611|0.17260869|0.33194647|0.01383318|Surface (mm), Overlay (px)|
|9|0.06712325|0.05237100|0.20462479|0.39795984|0.01538908|Surface (mm), Overlay (px)|
|10|0.07378733|0.05785094|0.20622353|0.44895814|0.01607681|Surface (mm), Overlay (px), Stretch|
|11|0.07885879|0.06244631|0.22152288|0.50258785|0.01662928|Surface (mm), Overlay (px), Stretch|

Logs in final-runs include all individual scores, measured cgroup peaks and rewards. Use ./launch oracle, ./launch oracle $(cat final-runs/fresh.seed) or ./launch with the name of a control after building the prescribed image. The image is disposable. No network or GPU slot is used.
