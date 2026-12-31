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
