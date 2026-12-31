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

Replaying the recorded workspace edits on the archived starter reproduced every metric record of the winning Harbor trial. See a-controls/r1_winner/README.md and verify_replay.sh. The immutable prefixes match across versions. The same source files were installed without adapters on Round 2. Control runs are under runs-r2/<name>. Results include the input digests, reward, full unrounded metrics and individual checks. Standalone and nop failures reflect integration checks. Accuracy evidence comes from the numerical controls.

| Run | Reward | Checks passed | Seconds | Failed regime groups | Failed continuous limits |
|---|---:|---:|---:|---:|---:|
| replay | 1.0 | 50/50 | 281.70 | 0 | 0 |
| r1_winner | 0.0 | 8/50 | 231.51 | 6 | 42 |
| strong_competent_baseline | 0.0 | 8/50 | 115.99 | 6 | 42 |
| decoupled_or_static | 0.0 | 8/50 | 109.12 | 6 | 42 |
| standalone_bypass | 0.0 | 0/1 | 1.05 | — | — |
| nop | 0.0 | 5/50 | 1.61 | — | — |
| dev1 | 1.0 | 50/50 | 127.36 | 0 | 0 |
| dev2 | 1.0 | 50/50 | 124.50 | 0 | 0 |
| fresh1 | 1.0 | 50/50 | 125.74 | 0 | 0 |
| fresh2 | 1.0 | 50/50 | 127.04 | 0 | 0 |
| holdout2 | 1.0 | 50/50 | 126.94 | 0 | 0 |
| holdout3 | 1.0 | 50/50 | 112.66 | 0 | 0 |
| holdout4 | 1.0 | 50/50 | 119.61 | 0 | 0 |
| holdout5 | 1.0 | 50/50 | 125.33 | 0 | 0 |

The strong control jointly fits both encodings, rotation, folding, beat and bias with the full wrap search. It models axial variation by a global polynomial expansion through degree five with additional high-order variance, omitting localized basis functions. The static control retains local flow, folding and bias estimation but assumes velocity frames are already registered. The standalone control installs a complete reconstruction in main.py, bypassing the required FEM import. It passes smoke and is rejected for changing the prefix. Nop leaves the starter unimplemented.

| Pooled errors | Jet | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.1131010 | 0.1156188 | 0.0925588 | 0.0501188 | 0.0418694 | 0.1768000 |
| strong_competent_baseline | 0.0126665 | 0.0146043 | 0.0151937 | 0.0020653 | 0.0082897 | 0.0247993 |
| decoupled_or_static | 0.0559904 | 0.0673705 | 0.0665859 | 0.0094400 | 0.0307689 | 0.1080986 |
| dev1 | 0.0084124 | 0.0083553 | 0.0102946 | 0.0013608 | 0.0044403 | 0.0140997 |
| fresh1 | 0.0086612 | 0.0085540 | 0.0105192 | 0.0013922 | 0.0045730 | 0.0144826 |

## Headroom and repeatability

Each scored population has 80 independent vessels per regime, 480 total. The larger inverse fit motivated reducing the count from 864 to preserve the CPU margin. There are three extra stage comparisons and four scrambled repeats. Scores and limits are compared without rounding. Each cell below gives development / combined validation headroom in percent, computed as 100 × (1 − error / ceiling).

| Group | Jet | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 20.72 / 18.62 | 17.53 / 18.68 | 18.92 / 19.08 | 18.16 / 18.93 | 19.83 / 18.93 | 16.72 / 19.82 |
| R02 | 21.69 / 18.65 | 21.93 / 18.25 | 21.35 / 18.55 | 21.46 / 18.98 | 21.45 / 19.58 | 22.81 / 18.57 |
| R03 | 20.46 / 22.34 | 19.59 / 21.70 | 20.00 / 21.78 | 20.54 / 21.42 | 18.69 / 20.93 | 19.40 / 23.93 |
| R04 | 22.38 / 20.47 | 20.67 / 16.99 | 19.91 / 17.47 | 20.08 / 17.87 | 19.60 / 17.15 | 22.56 / 16.65 |
| R05 | 20.82 / 22.19 | 18.43 / 21.14 | 18.64 / 20.53 | 18.07 / 20.05 | 17.42 / 19.86 | 16.97 / 20.84 |
| R06 | 22.15 / 17.47 | 20.41 / 18.24 | 20.42 / 18.48 | 21.02 / 17.95 | 20.30 / 18.30 | 19.95 / 17.80 |
| Pooled | 20.06 / 18.46 | 18.43 / 17.68 | 18.51 / 17.83 | 18.55 / 17.72 | 18.20 / 17.62 | 18.38 / 18.03 |

The validation column combines all five independent 480-vessel cohorts with equal weight, counting the repeated seed once. All reward decisions are made separately by the unmodified verifier for each cohort. The 15–24% design target holds for the development and combined validation means. Individual seed margins vary. The table lists every excursion, including the first held-out cohort that motivated the four extra draws. The task, oracle and limits remained frozen during these runs.

| Seed | Minimum % | Maximum % | Outside 15–24% |
|---|---:|---:|---|
| 91170452 | 10.87 | 28.09 | R04.Secondary 13.64%, R04.Wall 14.37%, R04.Continuity 13.96%, R04.Momentum 12.54%, R04.Blind 10.87%, R05.Jet 28.09%, R06.Jet 14.70% |
| 1154869776 | 16.29 | 23.68 | none |
| 1080303014 | 15.98 | 27.09 | R03.Jet 25.41%, R03.Blind 27.09% |
| 395244989 | 15.17 | 23.85 | none |
| 26082659 | 15.74 | 26.80 | R03.Blind 26.80% |

Development seed 23081347 and fresh seed 91170452 each produced identical metric records in two clean runs. The alternate seed changes vessel generation, schedule and direct-stage examples. For development and the combined validation set, minimum and maximum headroom were 16.649% and 23.934%. Slowest full test.sh run took 127.362 s, giving 4.55× against the stricter 580 s budget. Peak worker RSS was 74.15 MiB. These are manual Docker runs. No Round 2 native Harbor or new solver gate is claimed.

An early scoring design compared section maxima. It produced 1.0 rewards, yet the Jet margin varied from 11.27% to 24.63% across four pilot cohorts. That statistic also permitted a displaced peak. The final definition assesses axial velocity at the six fastest reference nodes of each section. The same oracle and controls were carried over. No cases were excluded or errors clipped. The archived peak experiment is in peak-pilot. Jet calibration uses four pilot cohorts, and the five unchanged metrics use all seven distinct pilot cohorts. The ceilings target 19.5% headroom by regime and 18.1% pooled, with a development guard. A separate validation seed is drawn only after freezing. See freeze_core.py and the input hashes under runs-r2.

Development logs include an early worker metadata error that stopped before scoring. Those trials were discarded. One preliminary calibration wrapper reported a parse error after saving results when it was updated in place. The release harness snapshots inputs before launch. All final receipts use the corrected worker and completed wrappers.

## Independent checks and reproduction

The generator audit checks fold validity, geometry, masks, input ranges, reference wall, flux and speed. confirm_metrics.py checks all six metrics independently on reference and perturbed fields. The upstream comparison executes the original PyTorch operators with a CPU scatter mean and the same directed edge list.

```text
23081347 480 max reference relative flux error 1.4432899320127035e-15 max reference speed 2.240147397466821
91170452 480 max reference relative flux error 1.3322676295501878e-15 max reference speed 2.248563738299786
6 cases, max absolute C M T errors [0.00000000e+00 5.82076609e-11 4.44089210e-16]
12 comparisons on physically admissible fields. Maximum absolute difference 2.6020852139652106e-17
```

Build with ./build.sh and run ./run.sh oracle trial-dev or ./run.sh oracle trial-fresh 91170452. Use ./run.sh <control> <new-run-name> for the controls. Rebuild with the archived environment to repeat the historical replay. The wrappers use the specified CPU and thread limits, offline networking, automatic removal and exit cleanup. The worker runs as nobody with one BLAS thread. Only the root grader sees the reference field. The public smoke uses an identity fold and checks shapes and finiteness only. Run python3 -B verify_r2.py to check the saved evidence and python3 -B audit.py to verify contract parity, attribution screening and the public manifest.
