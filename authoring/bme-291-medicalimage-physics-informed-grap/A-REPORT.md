# Role A | Round 2

**bme-291-medicalimage-physics-informed-grap** · T06_CPS · physics-robotics · ARM64 CPU

## Decision

Ready for independent Role B review. The archived solution scores 1.0 against Round 1 and 0.0 against Round 2. The contract, hidden generator, solution and control implementations live in separate trees. PUBLIC-HANDOFF.md contains only public details and hashes.

## System changes

The task still returns a single peak-systolic velocity field. The same immutable upstream graph operations compute the velocity Jacobian, Laplacian, continuity, pressure-free momentum and tangential wall traction. The CPU implementation uses the given outgoing edges. The upstream revision is 901ba3eeacb3feaffa43fe5d15c970a23a80bb2d. See PROVENANCE.md and UPSTREAM-LICENSE for scope and distribution obligations.

The earlier winner fit a global spectral field to wrapped two-compartment signals with a beat factor and fraction offset. Now every slab and acquisition also has two unknown tilt angles and an unknown coherent donor contribution. The specified donor may itself be masked. Its scanner background and velocity enter before corruption. Motion changes the projection of high axial speeds onto transverse axes. A real, spatially local jet shift drives lateral redistribution, and a circulation change can lag the shift. This separates persistent anatomy from abrupt acquisition changes. Coverage also falls near the jet. No latent variables or regime identifiers reach the candidate.

Jet measures axial velocity at the six fastest reference locations per section. A displaced high-speed core incurs error even if its maximum speed is right. Excess smoothing suppresses peaks and wall gradients. A flexible local fit can instead follow corrupted vectors, damaging continuity and momentum and extrapolating poorly across holes. A tilting slab can mimic secondary flow. The grader separately enforces speed, wall no-slip and flux at all 25 sections, including end planes, on every scored case. Pooled limits are tighter than the average corresponding regime limits.

The private solution uses a robust quadratic stationary fit, a flux-normalized disk model, divergence-compatible lifts for changing axial modes, smooth and localized axial functions and independent circulation. A higher-VENC initialization constrains the wrap search. The coupled complex fit differentiates through both signal locations and estimates slab nuisance parameters together with a shared field. It has no seed, regime, truth or fitted case lookup. The manufactured flow and motion models are research approximations without clinical validation.

## Mechanical evidence

Replaying the recorded workspace edits on the archived starter reproduced every metric record of the winning Harbor trial. See a-controls/r1_winner/README.md and verify_replay.sh. The immutable prefixes match across versions. The same source files were installed without adapters on Round 2. Control runs are under runs-r2 in directories named for the control. Each release run retains its input digests, reward and individual checks, plus unrounded metrics for completed numerical runs. Standalone and nop failures reflect integration checks. Accuracy evidence comes from the numerical controls.

| Run | Reward | Checks passed | Seconds | Failed regime groups | Failed continuous limits |
|---|---:|---:|---:|---:|---:|
| replay | 1.0 | 50/50 | 281.70 | 0 | 0 |
| r1_winner | 0.0 | 8/50 | 197.57 | 6 | 42 |
| strong_competent_baseline | 0.0 | 8/50 | 94.28 | 6 | 42 |
| decoupled_or_static | 0.0 | 8/50 | 103.35 | 6 | 42 |
| standalone_bypass | 0.0 | 0/1 | 0.74 | — | — |
| nop | 0.0 | 5/50 | 1.21 | — | — |
| dev1 | 1.0 | 50/50 | 101.30 | 0 | 0 |
| dev2 | 1.0 | 50/50 | 95.81 | 0 | 0 |
| fresh1 | 1.0 | 50/50 | 101.33 | 0 | 0 |
| fresh2 | 1.0 | 50/50 | 99.11 | 0 | 0 |

The strong control jointly fits both encodings, rotation, folding, beat and bias with the full wrap search. It models axial variation by a global polynomial expansion through degree five with additional high-order variance, omitting localized basis functions. The static control retains local flow, folding and bias estimation but assumes velocity frames are already registered. The standalone control installs a complete reconstruction in main.py, bypassing the required FEM import. It passes smoke and is rejected for changing the prefix. Nop leaves the starter unimplemented.

| Pooled errors | Jet | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.1131010 | 0.1156188 | 0.0925588 | 0.0501188 | 0.0418694 | 0.1768000 |
| strong_competent_baseline | 0.0126665 | 0.0146043 | 0.0151937 | 0.0020653 | 0.0082897 | 0.0247993 |
| decoupled_or_static | 0.0559904 | 0.0673705 | 0.0665859 | 0.0094400 | 0.0307689 | 0.1080986 |
| dev1 | 0.0084124 | 0.0083553 | 0.0102946 | 0.0013608 | 0.0044403 | 0.0140997 |
| fresh1 | 0.0085077 | 0.0083395 | 0.0102925 | 0.0013680 | 0.0044152 | 0.0140549 |

## Headroom and repeatability

Each scored population has 80 independent vessels per regime, 480 total. The larger inverse fit motivated reducing the count from 864 to preserve the CPU margin. There are three extra stage comparisons and four scrambled repeats. Scores and limits are compared without rounding. Each cell below gives development / independent validation headroom in percent, computed as 100 × (1 − error / ceiling).

| Group | Jet | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 21.20 / 18.69 | 17.88 / 17.77 | 19.10 / 17.55 | 18.39 / 17.48 | 20.06 / 17.00 | 16.58 / 16.73 |
| R02 | 22.15 / 20.09 | 22.43 / 21.36 | 21.74 / 21.64 | 21.67 / 20.06 | 21.42 / 20.20 | 23.18 / 20.28 |
| R03 | 18.87 / 16.89 | 18.66 / 18.58 | 19.05 / 19.62 | 19.74 / 18.84 | 18.08 / 18.29 | 17.50 / 18.65 |
| R04 | 21.86 / 22.64 | 21.69 / 19.27 | 20.75 / 19.01 | 20.75 / 18.51 | 20.57 / 20.74 | 23.69 / 20.17 |
| R05 | 19.32 / 20.24 | 17.73 / 21.35 | 18.21 / 21.62 | 17.83 / 20.77 | 17.26 / 22.13 | 16.39 / 20.32 |
| R06 | 23.22 / 22.35 | 20.93 / 21.68 | 20.84 / 20.29 | 21.65 / 21.66 | 20.79 / 22.07 | 20.65 / 23.17 |
| Pooled | 19.86 / 18.95 | 18.60 / 18.76 | 18.63 / 18.64 | 18.70 / 18.27 | 18.40 / 18.86 | 18.41 / 18.67 |

Development seed 23081347 and fresh seed 3913717684 each produced identical metric records in two clean runs. The alternate seed changes vessel generation, schedule and direct-stage examples. For development and the independent validation set, minimum and maximum headroom were 16.386% and 23.688%. Slowest full test.sh run took 101.329 s, giving 5.72× against the stricter 580 s budget. Peak worker RSS was 74.00 MiB. These are manual Docker runs. No Round 2 native Harbor or new solver gate is claimed.

## Calibration history

Initial pilots measured section maxima. That statistic also rewarded a misplaced peak. The release measures axial error across the fastest reference decile. The inverse solution and numerical controls did not change during this revision. The two archives peak-pilot and core-pilot retain the pilot evidence. The first core calibration yielded five 1.0 rewards but some individual margins fell outside 15–24% (10.87–28.09%). They remained in the calibration population, including the extremes.

The final limits use all nine core cohorts for Jet and all twelve compatible cohorts for the five other metrics. Each limit targets 19.5% headroom on the calibration mean by regime and 18.1% pooled, with a development guard. See freeze_core.py and core_calibration.log. The release validation seed was drawn after freezing the table, solution and verifier. The table above reports both release cohorts separately. These empirical margins do not guarantee the same band for arbitrary future samples.

Development logs include a worker metadata error that stopped before scoring. Those trials were discarded. A preliminary wrapper also reported a parse error after writing calibration results when it was updated in place. Release runs snapshot inputs before launch. Their receipts use the corrected worker and completed wrappers.

## Independent checks and reproduction

The generator audit checks fold validity, geometry, masks, input ranges, reference wall, flux and speed. confirm_metrics.py checks all six metrics independently on reference and perturbed fields. The upstream comparison executes the original PyTorch operators with a CPU scatter mean and the same directed edge list.

```text
23081347 480 max reference relative flux error 1.4432899320127035e-15 max reference speed 2.240147397466821
3913717684 480 max reference relative flux error 1.3322676295501878e-15 max reference speed 2.2480767998537443
6 cases, max absolute C M T errors [0.00000000e+00 5.82076609e-11 4.44089210e-16]
12 comparisons on physically admissible fields. Maximum absolute difference 2.6020852139652106e-17
```

Build with ./build.sh and run ./run.sh oracle trial-dev or ./run.sh oracle trial-fresh 3913717684. Use ./run.sh <control> <new-run-name> for the controls. Rebuild with the archived environment to repeat the historical replay. The wrappers use the specified CPU and thread limits, offline networking, automatic removal and exit cleanup. The worker runs as nobody with one BLAS thread. Only the root grader sees the reference field. The public smoke uses an identity fold and checks shapes and finiteness only. Run ./release-check.sh to check the saved evidence, archived edits, contract parity, identity screening and the public manifest.
