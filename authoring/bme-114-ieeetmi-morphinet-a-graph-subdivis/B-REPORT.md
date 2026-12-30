# Independent cine verification

**Needs Role A repair.** Native Harbor rejected the oracle. An offline Docker replay reproduced every case, including the full precision metrics and physical measurements. The fixtures and public ceilings remain frozen.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Exceptions | Verify seconds | Worker seconds | Sampled peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 18 | 2 | 0 | 17.677591 | 15.074 | 1087.7 |
| nop | 0.0 | 1 | 19 | 0 | 3.521641 | 1.119 | 910.2 |

The 600 s verifier timeout gives 33.94× the observed oracle verification time. The inference budget is 500 s. Memory is sampled across the grader and worker group using proportional resident and swap accounting with an RSS fallback. Short peaks between samples can escape detection.

## Failure and calibration

The slice-drift regime uses 0.90 mm pre-centering shift SD, within the public range. Normal RMS reached 0.0910173870066361 mm against 0.076. The 95th percentile position error reached 0.34430694265140616 mm against 0.267. The pooled normal RMS reached 0.04412591188573812 mm against 0.043. All other regime checks passed. Both resolutions passed every physical guard.

Every slab in that regime has at least 19 visible points in every frame. The minimum singular value of the observed two-column normal matrix is 0.641515. The reference fits independently penalized slab offsets without explicitly enforcing the specified equal-slab mean. Role A should test an exactly centered offset basis and revalidate all metrics, including pooled tail headroom. The replay establishes the failure, without establishing its sole cause.

Headroom is 100 × (1 − error / ceiling). Worst means the maximum of the 12 individual errors. Full precision values are in the control and Harbor JSON files.

| Axis | Aggregation | Oracle | Strong | Continuous variant | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|
| coarse | Mean | 0.267246794 | 0.268948918 | 0.268948918 | 0.342 | 21.86% |
| coarse | Worst | 0.294793047 | 0.295119668 | 0.295119668 | 0.38 | 22.42% |
| normal | Mean | 0.044125912 | 0.032935698 | 0.030967526 | 0.043 | -2.62% |
| normal | Worst | 0.091017387 | 0.039195945 | 0.041463507 | 0.076 | -19.76% |
| tail | Mean | 0.160281679 | 0.127043770 | 0.121986383 | 0.171 | 6.27% |
| tail | Worst | 0.344306943 | 0.145637612 | 0.155727236 | 0.267 | -28.95% |
| strain | Mean | 0.002810412 | 0.007055315 | 0.002734607 | 0.00405 | 30.61% |
| strain | Worst | 0.004248153 | 0.007908000 | 0.003857018 | 0.0068 | 37.53% |
| jerk | Mean | 0.061212400 | 0.047431127 | 0.047379613 | 0.081 | 24.43% |
| jerk | Worst | 0.068910173 | 0.054184052 | 0.054080307 | 0.12 | 42.57% |
| pump | Mean | 0.084490211 | 0.219112941 | 0.220952322 | 0.14 | 39.65% |
| pump | Worst | 0.149853437 | 0.371040635 | 0.344364483 | 0.308 | 51.35% |

## Offline discrimination

| Control | Passed | Failed | Regimes failed | Pooled failures | Reward |
|---|---:|---:|---:|---|---:|
| archived-original | 4 | 16 | 12 | normal, tail, strain, pump | 0.0 |
| archived-quartic | 7 | 13 | 9 | normal, tail, strain, pump | 0.0 |
| continuous | 17 | 3 | 2 | pump | 0.0 |
| naive | 2 | 18 | 12 | coarse, normal, tail, strain, jerk, pump | 0.0 |
| nop | 1 | 19 | 12 | coarse, normal, tail, strain, jerk, pump | 0.0 |
| standalone-bypass | 1 | 19 | 12 | coarse, normal, tail, strain, jerk, pump | 0.0 |
| strong-competent-baseline | 8 | 12 | 10 | strain, pump | 0.0 |

The standalone predictor runs separately and leaves the hooks unchanged. Naive unwraps in time with no dense correction. The strong implementation uses temporal extrapolation, robust circular regression, quadratic and Gaussian spatial features, third-difference smoothing and robust joint registration with Helmert contrasts. It fails pooled strain and pumping. The continuous variant evaluates the same coarse fit directly at dense coordinates before correction. The archived controls replay the early winning baseline and the later winning quartic. The latter matches the archived independent quartic in both source hashes.

## Design and audit

All 12 public hashes matched. The public payload contained no identified provenance leaks. The authorized arm64 image defaults to root. Both oriented meshes have two opposite incidences per edge. The test tree was independently written and frozen before consulting any reference implementation or archived control. See b-controls/freeze.sha256.

The fixed backend constructs both meshes from the labeled OBJ. Seed 1140800 plus regime index fixes anatomy, motion, encoding and noise. The generator evaluates one continuous field on the surface and anisotropic grid, interpolates complex channels through LocalMeshWarper and separately projects surface movement with centered slice translations. Across both resolutions truth reaches 12.66531 mm maximum travel, 0.636688 minimum projected ratio and 1.003862 maximum area ratio.

The 12 equally weighted sequences cover oblique encoding, delayed focal loss, reversing shear, slice drift, phase void, surface gap, low signal quality, torsion, dyssynchrony, short periods, long periods and combined stress. Each tests six ceilings plus all-frame displacement and face bounds. Six additional checks enforce pooled ceilings. Submission and execution bring the completed count to 20.

The parent verifies fixed files, stages both hooks in a fresh directory and keeps truth outside the inference process. The unprivileged worker calls the original driver, including subdivision, lifting and shape, dtype and finiteness checks. The parent validates output sizes and scores against its own arrays. Contract inputs are always well formed. Invalid returns and execution failures fail closed. This shared container does not guarantee detection of every prohibited form of state or side channel.

Native job records are under synth/b-verify-jobs with the task ID and agent suffix. The private b-controls/run.sh reruns individual Docker controls. Earlier work and job directories were preserved under blind-backup.OeTHjf.
