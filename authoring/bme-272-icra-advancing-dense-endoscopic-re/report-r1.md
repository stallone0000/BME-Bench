# Round 1 tracking and mapping

## What changed

The archived winner uses a single pose for an entire frame, a six-term disparity field, scalar gain and offset, a shared smooth surface and native-sample color refinement. A fixed pose cannot account for changing camera centers along a scan. Spatial lamp drift also looks like tissue contrast, and channel balance can change partway through a sweep. Incorrectly assigning those changes to motion distorts the inferred trajectory. Over-smoothing suppresses stereo noise and loses surface slopes and vessel detail. Strong rejection of highlights also reduces depth and color support under motion.

The phantom now traces synchronized rolling RGB-D rays at their own camera centers. Acceleration can reverse the motion during readout. The source of specular light moves with the camera, and the simulator solves for acquisition row when measuring overlap and arranging intermittent visibility. The light field, color balance, sensor drift and odometry change independently. The score measures within-scan displacement in camera coordinates separately from mid-scan position and orientation. A physical bound on endpoint derivative norms limits the whole readout since the derivative is affine. For Z ≥18, fy ≤61.2 and |y−cy| ≤25, the absolute projected row speed at a row crossing is at most 8 sqrt(61.2²+25²)/(47·18) < 1. This prevents a point overtaking the scan at the crossing. The fixed engine accepts an omitted scan as the physical zero-motion model so the archived solution runs unchanged.

The public smoke is still a single flat field. The contract covers scan timing, units, calibration classes, accepted tuples, physical and numerical bounds, the offline execution model, the renderer, aggregation, conservative early rejection and the exact twelve limits. The private simulator and solution are outside the image. The build uses the local arm64 imaging base without downloads. audit.py checks the anonymous files, copied operators, hashes and limits.

## Implementation and provenance

PROVENANCE.md and UPSTREAM-LICENSE give the source pin and private attribution. The fixed camera, backprojection, projected footprint, central normals, pose conversion and oriented-disc inspection remain in the execution path. The engine now executes directly in the unprivileged worker. The oracle uses the starter surface initializer and point-to-plane projection. It updates camera, scan, inverse-depth field, channel gains, spatial gain and black level together. It intersects row rays with a shared tangent model, then addresses the reverse projection at the acquisition time in the mapping stage. Robust fusion discounts brighter outliers. Reliable frame-zero observations retain extra weight in map refinement to limit common drift. These are engineering tests on simulated rigid tissue, with no claim of measured patient performance or validation of nonrigid motion.

## Evidence and calibration

The recorded workspace edits were replayed from the successful Harbor trial. See a-controls/r0_winner/README.md. check-recovery.sh reproduced all five archived unrounded R01 scores and minimum coverage exactly in Docker. On the first rolling-shutter diagnostic with 84 bursts the unchanged solver had 1.62938 mm position error, 2.51611 degrees rotation error and 0.03637 RGB RMSE, failing all 12 profile means. This already fails on inherited axes. runs/r1/prelim-r0.json retains that diagnostic with provisional ceilings.

The first seven-burst-per-profile pilot and two independent draws are in devpilot.json, validation.json and blind.json under runs/r1. Both validation draws passed their respective provisional checks. Worst-case headroom varied sharply, down to 2.25% for position. A subsequent 168-burst pilot (expanded.json) took 149.305 s, with excessive slack on worst motion errors. Those pilots are calibration data. They are excluded from the final run matrix.

The final 96 scored bursts represent six acquisition problems. Each contains four cases of each of two profiles on each of two independent draws. Sweep extent combines nominal and wide parallax. Odometry drift includes combined disturbances. Stereo calibration includes offset and curvature. Lighting includes reflection and radiometric drift. Corrupted support combines anchor holes and clustered mismatches. Surface-normal uncertainty combines correlated stereo noise and steep relief. Each regime has an independent ceiling on each of six axes. The paired design reduces sensitivity to a small number of camera paths. A single stress profile is not separately thresholded. Three further cases check range boundaries and strong glints with border loss. Four repeats in reversed order run in a second worker.

The first paired trial (paireddev.json and paired.json) had 14.62% position margin on the fresh worst case. The next calibration split (runs/r1/final, seed in lock5.seed) passed but had only 0.69% worst position margin. This evidence, including the tail variation, informed the motion limits. The calibration history remains separate from runs/r1/verified. Superseded in-progress control jobs were stopped when their test versions were retired. No partial job counts as a control.

Development uses 31012721. The final independent validation master was drawn after lock6.sha256 and lock6-private.sha256 were written. The two seed streams use the same fixed transformation of their respective masters. The final validation master is 1563546542500120167. The seed audit in runs/r1/verified/seeds.txt found no burst overlap with development or calibration. Original, pre-tightening 30/30 results are in runs/r1/release/dev1.json and fresh1.json. Rotation had 25.59% worst-regime headroom on the unseen draw. I tightened that ceiling from 0.358 to 0.350 degrees, then reran the same seeds. This one final threshold used the held-out result. No solver change, distribution change or relaxation followed that draw. The original blind outputs clear the tighter threshold as well. The headroom target describes these measured populations, not a guarantee on arbitrary new draws. Role B should use an independent draw.

## Negative controls

* r0_winner runs the unchanged, numerically cross-checked archived solution.
* strong_competent_baseline uses the reference multiscale optimizer, robust residuals, quadratic disparity, full lighting and color model, scan velocity, midpoint pose and multiview refinement. It assumes a constant camera velocity within the short readout, a common first-order approximation. Its three acceleration columns have zero support. It loses on motion while still producing useful maps.
* uniform_exposure retains acceleration and channel gains but assumes spatially uniform lighting. This tests a separate source of bias.
* decoupled_or_static combines odometry with median filling and Gaussian filtering of the first view.
* standalone_bypass implements multiview splatting in a separate entry point while leaving both required callbacks untouched. nop leaves the starter as distributed.

The early rejection bound divides the sum of completed means by six. It gives every unseen burst zero error. Failed regime counts below include only measured failures. No partial pooled mean is presented as a full score. The standalone and nop controls fail the two required module checks. They have no measured regimes.

## Measurement

Each margin is 100 × (1 − observed error / published ceiling). Worst denotes the largest regime mean on that axis. Each full run includes three physical probes, reverse-order replay in another process and the memory, integrity, physical and coverage tests. The audit compares unrounded regime dictionaries across repeats. Run from this directory using design.md. CPU pinning in the final local runner permits scheduling on the host's performance cores within the same two-CPU quota. The task itself has no affinity requirement.

