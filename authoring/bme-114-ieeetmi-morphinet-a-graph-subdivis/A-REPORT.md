# Cine registration repair

The contract now fixes both targets in the ED heart frame. It specifies equal weighting over all distinct dense slab IDs in each frame before masking. Subtracting a common vector d from every centered shift changes the mean to −d. Thus either sign of the reported 0.8 s mm translation breaks the registration constraint in every scored frame. The coarse call sees only the first acquisition. Its fixed 0.36 mm background translation contributes 0.241 mm RMS or less over the seven frames, below the 0.342 mm pooled ceiling. The contract now quantifies the additional affine bias, plane jitter, sampling, noise, outliers, coverage and motion scales. This addresses the common translation ambiguity without asserting unique recovery from noisy data.

The private Docker regression inspects the actual generator and tests both signs of the witness. It verifies projection equivalence, rejection by the mean constraint and rank two for the observed in-plane normal matrix in each slab and frame. Results were 84 frames, max absolute shift mean 5.95e-17 mm, minimum visible slab count 3, minimum singular value 0.058409. The minimum count measures visible vertices per slab. The frozen generator, verifier and oracle hashes all match regional-freeze.sha256. The only public change is CONTRACT.md. The in-house strong control now enforces exact equal-slab centering in its fit.

## Prior regional calibration

The previous independent quartic passed twice and the cubic missed only pooled pumping. Their two source modules are each checked byte for byte against the independent controls. The repair preserves the independent acquisition seeds, 12 regimes, six metrics and physical guards. Two separated ventricular sectors now undergo delayed loss of shortening and reversing shear. The same continuous motion drives both complex volume sampling and signed surface measurements. Reference geometry is checked at both resolutions. Spatially global fits can still track the bulk but blur local gradients, affecting strain, normal error and the position tail.

## Execution

The private audit matches the OBJ records and subdivision function AST to the pinned checkout. The driver constructs 1,558 and 6,238 point meshes from 388 labeled vertices using oriented subdivision and normalized neighbor updates. The first hook resolves wrapped motion. The driver lifts it along 4,680 edges before the second hook estimates dense corrections from incomplete normal projections. The revised reference uses more localized radial basis functions with weaker coarse shrinkage, temporal regularization and robust joint slab registration. It uses only observations, without case identifiers or trained weights. These synthetic kinematic scores do not establish clinical performance.

Both edited hooks and four protected file hashes are required. The verifier holds truth in the parent and stages only the permitted files. The worker shares the container and is not a security sandbox. A standalone program leaves both hooks unchanged. The decoupled control uses motion alone. The in-house strong baseline combines quartic motion, cubic residuals, robust strip alignment and safety projection. The independent cubic and quartic controls both use circular extrapolation, joint regularized correction and temporal smoothing.

## Offline ARM64 Docker results

Run ./gate.sh then python3 audit.py from the authoring directory. Image sha256:4f994f6ebaf76be44c0dbeec5d1a2c431394efe8230e279865a8148b2446c8de uses two CPUs and no GPU. Each run uses a fresh auto-removed container with 3 GiB memory and swap-total limits. Times include grading. Peaks use cgroup memory.peak. Raw logs are under runs/. Previous Harbor jobs and the independent freeze predate this repair.

| Run | Regimes passed / 12 | Multi-axis misses | Reward | Seconds | Peak MiB | Pooled misses |
|---|---:|---:|---:|---:|---:|---|
| nop | 0 | 12 | 0.0 | 5.722 | 652.59 | coarse, normal, tail, strain, jerk, pump |
| standalone_bypass | 0 | 12 | 0.0 | 5.118 | 651.40 | coarse, normal, tail, strain, jerk, pump |
| decoupled_or_static | 0 | 12 | 0.0 | 5.472 | 653.30 | normal, tail, strain, pump |
| strong_competent_baseline | 0 | 11 | 0.0 | 5.520 | 660.00 | normal, tail, strain, pump |
| independent_quadratic | 0 | 12 | 0.0 | 6.631 | 645.98 | coarse, normal, tail, strain, jerk, pump |
| independent_cubic | 0 | 12 | 0.0 | 10.325 | 730.54 | normal, tail, strain, pump |
| independent_quartic | 2 | 8 | 0.0 | 7.007 | 660.96 | normal, tail, strain, pump |
| oracle1 | 12 | 0 | 1.0 | 30.570 | 791.66 | None |
| oracle2 | 12 | 0 | 1.0 | 26.144 | 792.07 | None |

Oracle scores, geometry and decisions matched exactly. Timeout headroom is 19.6×. Both runs passed all individual and pooled checks. Discrete gates require exact shapes, finite floating arrays, both edits and every protected hash. They have no fractional margin.

## Calibration

Headroom is 100 × (ceiling − error) / ceiling. Worst is the largest regime value for that metric.

| Metric | Scope | Oracle | Independent quartic | Independent cubic | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|
| coarse | mean | 0.273102278 | 0.298297132 | 0.325394567 | 0.342 | 20.15% |
| coarse | worst | 0.303466577 | 0.325940076 | 0.357701875 | 0.38 | 20.14% |
| normal | mean | 0.034482608 | 0.081308726 | 0.112253892 | 0.043 | 19.81% |
| normal | worst | 0.061139498 | 0.118073624 | 0.156645453 | 0.076 | 19.55% |
| tail | mean | 0.136527698 | 0.288255052 | 0.402890656 | 0.171 | 20.16% |
| tail | worst | 0.213759143 | 0.379124186 | 0.603861739 | 0.267 | 19.94% |
| strain | mean | 0.003243994 | 0.007505907 | 0.009130991 | 0.00405 | 19.90% |
| strain | worst | 0.005456664 | 0.009540892 | 0.011424181 | 0.0068 | 19.75% |
| jerk | mean | 0.065049050 | 0.072269353 | 0.078012663 | 0.081 | 19.69% |
| jerk | worst | 0.095944027 | 0.103384220 | 0.106190298 | 0.12 | 20.05% |
| pump | mean | 0.112023074 | 0.413365484 | 0.725088193 | 0.14 | 19.98% |
| pump | worst | 0.246540790 | 0.745811452 | 1.365986954 | 0.308 | 19.95% |

Physical invariants are absolute guards across all vertices, faces, times and scales. For the lower bound the margin uses (value − floor) / floor.

| Oracle guard | Extreme | Requirement | Margin |
|---|---:|---:|---:|
| Motion mm | 11.45617739 | ≤ 23.5 | 51.25% |
| Projected orientation | 0.61035632 | ≥ 0.3 | 103.45% |
| Area ratio | 1.08019281 | ≤ 1.35 | 19.99% |

## Individual ceiling violations

| Regime | Independent quartic | Independent cubic | In-house strong |
|---|---|---|---|
| short-wide | normal, strain, pump | normal, tail, strain, pump | tail, strain, pump |
| elongated | tail, strain | tail, strain | tail, strain |
| twist | pump | strain, pump | tail, strain |
| countertwist | normal, tail, strain, pump | normal, tail, strain, pump | normal, tail, strain, pump |
| hypokinetic | normal, tail, strain | normal, tail, strain, pump | normal, tail, strain |
| dyssynchronous | Pass | normal, pump | tail |
| misregistration | Pass | normal, tail, strain, pump | normal, tail, strain |
| phase-void | normal, tail, strain, pump | normal, tail, strain, pump | normal, tail, strain |
| missing-contour | tail | normal, tail, strain, pump | tail, strain |
| weak-signal | normal, tail, strain, pump | normal, tail, strain, pump | normal, tail, strain, pump |
| aliasing | normal, pump | normal, tail, strain, pump | normal, tail, strain |
| combined | normal, tail, strain, pump | normal, tail, strain, pump | normal, tail, strain, pump |
