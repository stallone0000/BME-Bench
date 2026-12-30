# Role A · Round 1 registration verification

**Ready for Role B.** The recovered winner went from 1.0 to 0.0. The upgraded baseline failed 6 of six regime means. Four complete reference runs scored 1.0 with identical per-seed case records. All 36 measured margins were between 15.27% and 23.43%. The slowest run retained 8.94× runtime headroom.

## Change in clinical task

Each patient undergoes two observed force probes, two retraction views and a partial unloading view. Six compact modes respond to a two-axis measured force through one patient-specific compliance matrix. The first two loads span both directions. The retractor hides all responsive triangles for the remaining epochs. At those times a single image cannot determine the bed response. Earlier submitted coefficients drive the fixed per-mode relaxation state, including at unloading. Sensor bias varies across each image and changes from view to view. Each answer remains 1,630 float64 numbers. The original winner needs no compatibility wrapper.

The verifier sends one acquisition at a time through a socket to a worker running as UID 65534. It receives a complete immutable packet before sending the next one. No future files are staged. A separate trusted replay recomputes both stages and the history from the packets. Fixed-file integrity, support, pose conditioning, finite values, rotation and motion bounds, edge ratios, normals, depth, rendered occupancy and the signed volume ratio of every centroid tetrahedron are mandatory. Geometry violations fail immediately at the affected epoch. Every accuracy metric must pass the 90-epoch pooled mean, all six 15-epoch regime means and all 18 five-epoch patient means. A single epoch can exceed an accuracy mean ceiling. The hard geometry barriers always apply.

Repeating the documented CPU and float64 adaptations of the pinned upstream camera, matching, SVD, rotation, attention and warp code reproduced the shipped operator module byte for byte. See PROVENANCE.md and r1/integrity.log. The two-probe phantom and electronics model extend the scale and invisible-tissue problems identified in Section VI. The reference fits descriptor blends, estimates a rigid placement of the deformed organ, reweights vertex nominations, then refines pose, range calibration, tissue modes and residual phases at projected first hits. It carries the inferred load response through occlusion and compensates committed relaxation. The 0.055 mm per-axis wave is present in actual rendered geometry and descriptors. The decoder can only emit the supplied physical modes. No constant penalty is added to a score.

## Recovery and tests

The original Harbor trial stored edit history without a source snapshot. r1/extract.py and replay-edits.sh recover the persistent edits on the archived stubs. r1/winner.py verifies all three recovered files and compares the 57 Round 0 case records with the native archive, including every floating metric. All matched. The preserved solver is under a-controls/r0_winner. The private final runs below use r1/trial.sh, the ARM64 imaging image, two CPUs, 4 GiB, offline networking and disposable containers. Times include solution installation and verification inside the container. A dash indicates a check that was never reached. Logs and JSON files share the run names below.

| Run | Reward | Checks passed | Commits | Regime means failed | Worker s | Total s | Sampled peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| release-dev | 1.0 | 123/123 | 90 | 0 | 44.370 | 54.881 | 652.2 |
| release-repeat | 1.0 | 123/123 | 90 | 0 | 50.249 | 59.997 | 650.0 |
| release-validation | 1.0 | 123/123 | 90 | 0 | 37.057 | 42.635 | 651.2 |
| release-validation-repeat | 1.0 | 123/123 | 90 | 0 | 53.711 | 64.217 | 647.1 |
| release-winner | 0.0 | 94/123 | 90 | 6 | 161.381 | 169.159 | 827.8 |
| release-strong_competent_baseline | 0.0 | 94/123 | 90 | 6 | 43.379 | 56.848 | 623.5 |
| release-decoupled_or_static | 0.0 | 93/123 | 90 | 6 | 9.801 | 18.069 | 536.2 |
| release-standalone_bypass | 0.0 | 0/1 | 0 | — | — | 1.602 | — |
| release-nop | 0.0 | 1/2 | 0 | — | 3.286 | 7.190 | 496.2 |
| release-no_transfer | 0.0 | 94/123 | 90 | 6 | 43.481 | 53.057 | 659.1 |

The winner passed all 90 per-epoch geometry checks. Its pooled material error rose to 1.480 mm, and all six regime means failed. The strong control uses robust initial correspondences, triangle interpolation, entropy reweighting, joint dense range and descriptor refinement, four sensor coefficients, committed memory and the two-load transfer model. It treats the unresolved displacement as measurement noise and estimates only the physical response basis. The static control estimates a robust similarity with zero instantaneous coefficients. The standalone IRLS program replaces the adapter and fails the digest check. The starter fails on the missing matching method. The additional ablation keeps the full reference fit and uses a minimum-norm unobserved command with no probe transfer. Its failure isolates the need for history. It matches both probe errors exactly, then at first occlusion the mean bed error changes from 0.0703 mm with transfer to 1.2171 mm without it. Independent aggregation of the epoch logs is in r1/release-rescore.log.

| Pooled error | Reference | Winner | Strong | Static | No transfer |
|---|---:|---:|---:|---:|---:|
| initial | 1.5925038 | 1.7777769 | 1.5926089 | 2.8516939 | 1.5968479 |
| material | 0.0921361 | 1.4798806 | 0.3754924 | 4.3284238 | 0.7792597 |
| bed | 0.0695468 | 1.1132385 | 0.2664396 | 3.1344358 | 0.5948192 |
| lift | 0.0663986 | 0.6455620 | 0.0994839 | 1.4380387 | 0.2188991 |
| strain | 0.3217817 | 1.7772273 | 0.4279605 | 4.0997407 | 1.0340745 |
| increment | 0.0863342 | 0.6154516 | 0.1863184 | 1.8543740 | 0.3734857 |

## Calibration and validation

Development seed 582916 and additional calibration suites were used during authoring. Seed 254623392 passed the preliminary verifier but had 14.61% pooled increment headroom. It is classified as calibration. The pooled increment limit changed from 0.108 to 0.110 mm. A writable copy of each received packet also removed a tensor warning in trusted replay. On the next batch, seed 4016128510 passed with margins of 24.80% on worst-regime initial placement, 14.56% on worst-regime increment and 14.63% on worst-patient material. It is also calibration. Their ceilings moved from 2.135 to 2.090 mm, 0.115 to 0.116 mm and 0.126 to 0.127 mm respectively. These adjustments left the reference implementation, patient generator, metric formulas and calibration rewards unchanged. Seed 2212635639 passed but had 25.93% headroom on worst-patient initial placement, so that limit was reduced from 2.400 to 2.335 mm. It is retained as calibration as well. All 18 ceilings were frozen before drawing the new random validation seed 1940906738. The validation launcher changes only the seed constant in an ephemeral copy of tests. Each batch independently generates 18 anatomies, 90 frames and 123 checks. Repeat comparisons exclude timings and memory.

Headroom is 100 × (1 − error / ceiling). Regime and patient rows report the largest mean on each axis independently. Strain is percent and the other errors are mm.

| Scope | Error | Ceiling | Dev | Dev margin | Validation | Validation margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | initial | 1.970 | 1.59250381 | 19.16% | 1.54985128 | 21.33% |
| Pooled | material | 0.115 | 0.09213607 | 19.88% | 0.09295766 | 19.17% |
| Pooled | bed | 0.086 | 0.06954677 | 19.13% | 0.06943668 | 19.26% |
| Pooled | lift | 0.082 | 0.06639863 | 19.03% | 0.06678369 | 18.56% |
| Pooled | strain | 0.398 | 0.32178169 | 19.15% | 0.32551909 | 18.21% |
| Pooled | increment | 0.110 | 0.08633417 | 21.51% | 0.08682801 | 21.07% |
| Regime | initial | 2.090 | 1.68241327 | 19.50% | 1.62234765 | 22.38% |
| Regime | material | 0.119 | 0.09472858 | 20.40% | 0.09565857 | 19.61% |
| Regime | bed | 0.090 | 0.07121292 | 20.87% | 0.07069038 | 21.46% |
| Regime | lift | 0.084 | 0.06691608 | 20.34% | 0.06763543 | 19.48% |
| Regime | strain | 0.410 | 0.32930421 | 19.68% | 0.33204387 | 19.01% |
| Regime | increment | 0.116 | 0.08951972 | 22.83% | 0.09474110 | 18.33% |
| Patient | initial | 2.335 | 1.97833557 | 15.27% | 1.84846390 | 20.84% |
| Patient | material | 0.127 | 0.09723893 | 23.43% | 0.10399875 | 18.11% |
| Patient | bed | 0.095 | 0.07281637 | 23.35% | 0.07420620 | 21.89% |
| Patient | lift | 0.086 | 0.06789024 | 21.06% | 0.06846440 | 20.39% |
| Patient | strain | 0.425 | 0.34100648 | 19.76% | 0.33633549 | 20.86% |
| Patient | increment | 0.125 | 0.10001576 | 19.99% | 0.09827226 | 21.38% |

The slowest worker took 53.711 s of 480 s and the longest end-to-end check took 64.217 s of 600 s. r1/release-audit.log covers all 180 frames, probe invertibility, coefficient recovery, retracted support, signal bounds, camera interpolation, residual phases, signed volumes, exact-geometry metric checks and rejection of invalid replay states. Across the two release batches, the minimum number of jointly clean samples was 345, the minimum metric anchor was 6.927 mm and the minimum normalized singular value was 0.01192. Reference volume ratios ranged from 0.612 to 1.474. Sampling memory at 40 ms intervals can miss brief spikes. This benchmark uses phantoms, with no clinical safety or generalization claim. The socket protocol enforces acquisition order. Arbitrary hostile Python and reproducibility across other library versions are outside this empirical verification.

## Reproduction

From the benchmark root build the environment with the tag `bmebench-a-bme-104-ieeetmi-landmark-free-preoperative:r1`. Use `bash authoring/bme-104-ieeetmi-landmark-free-preoperative/r1/trial.sh oracle check` for development, append `1940906738` for validation, or replace oracle with a directory name from a-controls. Run labels determine output filenames. The private r1/reproduce.sh wrapper repeats the build, audits, controls, margin checks and cleanup in a fresh output directory. Preliminary evidence is under r1/history. One redundant Docker launch on a superseded build was stopped before scoring and is excluded from the results. The private manifest r1/freeze.sha256 covers the task. PUBLIC-HANDOFF.md lists all ten public digests. The earlier B and C reports describe Round 0. Independent Round 1 review is pending.
