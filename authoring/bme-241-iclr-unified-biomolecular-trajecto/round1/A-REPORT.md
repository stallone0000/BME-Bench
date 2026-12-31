# Round 1 Role A engineering report

## Scope

The decoder still has seven inputs, a velocity and a denoiser output, and the original immutable operator prefix. The upstream conditional bridge sampler now generates the intermediate before masking and post-bridge acquisition faults. The verifier uses the pinned prefix in a separate namespace for sampling and cross-checks drift and denoising independently. The upstream Kabsch routine defines alignment. The synthetic four-helix system uses proper rotations, inertial collective modes and collision screening. Each helix has to match the full reference by a proper rigid transform at every endpoint. A mirrored or stretched helix fails even if its neighboring distances are legal.

The equilibrium ensemble lacks the transient screw state. Genuine switches and coherent readout offsets can both shift an entire helix axially across several records. Only the former carries a coupled spin. Overlapping registration faults, missing chains and changing anisotropic gains confound pose and state inference. The verifier tests six physical and acquisition regimes with 64 assemblies each, 55,296 scored transitions per suite, and one independent repeat check. The six stresses are magnification changes, persistent false register, extended occlusion, rapid exchange, biased static sampling and mixed bridge precision.

The oracle fits a curved chart to the resting ensemble. It iterates robust pose consensus, temporal inference over resting and signed active-chain states with a nuisance translation, segmented gain regression and a banded collective trajectory fit. Final proper rigid projection and separation protect geometry. Only call arguments and installed numerical libraries enter the fit. The smoke example is a degenerate static input. It contains no private motion or error draws.

Over-smoothing suppresses fast changes while overcalling switches adds spurious motion to quiet chains. Frame accuracy is sensitive to calibration and pose, whereas inter-chain contacts test local packing. During whole-chain gaps a purely axial excursion can be unobservable. The dedicated gap score measures transverse packing, with full 3D motion and positions still counted by the other scores. These are controlled computational phantoms. No experimental or clinical validation is claimed.

## Evidence

The original trial edits are preserved under a-controls/r0_winner. Its archived Round 0 replay matches all 60 original regime means and all five pooled errors exactly. The same two Python files were installed unchanged on Round 1. The winning method builds a three-mode polynomial ensemble model with thermal corrections, learns second-order dynamics, estimates rigid poses and allows one displaced chain. Its observation model lacks detector gains. Its slip model can explain away true axial motion, and the static ensemble cannot supply the missing screw branch. The calibration and matched-filter controls below test these mechanisms separately.

Numerical controls completed every case with valid fields and geometry. Regime failures below are accuracy failures for those controls.

| Run | Reward | Checks | Failed regimes | Test wall s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| r0_winner-previous | 1.0 | 143/143 | — | 114.310 | 593.27 |
| dev-1 | 1.0 | 401/401 | 0 | 55.407 | 552.13 |
| dev-2 | 1.0 | 401/401 | 0 | 62.198 | 551.91 |
| fresh-1 | 1.0 | 401/401 | 0 | 60.342 | 550.87 |
| fresh-2 | 1.0 | 401/401 | 0 | 72.341 | 551.57 |
| r0_winner | 0.0 | 390/401 | 6 | 323.087 | 598.49 |
| strong_competent_baseline | 0.0 | 390/401 | 6 | 43.195 | 553.47 |
| decoupled_or_static | 0.0 | 390/401 | 6 | 23.578 | 547.00 |
| standalone_bypass | 0.0 | 5/401 | — | 14.699 | 526.07 |
| nop | 0.0 | 5/401 | — | 14.974 | 526.39 |
| uncalibrated | 0.0 | 392/401 | 6 | 57.719 | 550.13 |
| matched_filter | 0.0 | 391/401 | 6 | 62.874 | 554.20 |

The strong baseline fits the nonlinear ensemble and robust dual-channel poses jointly with temporally regularized modes. It uses a bounded screw matched filter, median smoothing, local gain regression and proper rigid projection. The static control fits the reference to the visible intermediate. The standalone CLI contains the full reconstruction algorithm and runs on a sample, but never installs the required method. Both it and the untouched starter raise NotImplementedError on all cases. Two additional ablations isolate the contributions of detector calibration and switch inference. The latter keeps segmented gains and pose consensus but uses the baseline matched filter.

| Numerical control | Frame | Fast | Quiet | Contacts | Gaps | Failed pooled axes |
|---|---:|---:|---:|---:|---:|---:|
| r0_winner | 1.1322634 | 1.1640207 | 0.2722548 | 0.0174153 | 0.5698073 | 5 |
| strong_competent_baseline | 0.5689195 | 0.5109669 | 0.2901022 | 0.0075141 | 0.3424519 | 5 |
| decoupled_or_static | 1.7303434 | 1.2795131 | 0.2683645 | 0.0334530 | 1.0788675 | 5 |
| uncalibrated | 0.6558286 | 0.3328780 | 0.1851265 | 0.0067650 | 0.3509404 | 3 |
| matched_filter | 0.4893714 | 0.4843594 | 0.2723089 | 0.0071684 | 0.3215862 | 4 |

The uncalibrated fit meets both pooled motion ceilings but misses frame, contact and gap accuracy. The matched filter with segmented calibration meets the pooled gap target while missing both motion ceilings, frame and contact accuracy. Both fail at least one axis in every regime.

## Oracle margins

Headroom is 100 × (1 − error / limit). Worst is the largest of six regime means separately for each axis. Contacts are fractions, all other errors are in Å. The field and geometry invariants permit zero violations. Percentages do not apply to these discrete checks.

| Reduction | Axis | Ceiling | Dev | Dev margin | Fresh | Fresh margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | obs_frame | 0.446 | 0.36076415 | 19.11% | 0.36246165 | 18.73% |
| pooled | fast | 0.355 | 0.28477936 | 19.78% | 0.28003164 | 21.12% |
| pooled | quiet | 0.19 | 0.15330950 | 19.31% | 0.15132945 | 20.35% |
| pooled | contact | 0.00591 | 0.00477661 | 19.18% | 0.00476334 | 19.40% |
| pooled | chain_gaps | 0.324 | 0.25813409 | 20.33% | 0.25553707 | 21.13% |
| worst | obs_frame | 0.47 | 0.38284471 | 18.54% | 0.38686279 | 17.69% |
| worst | fast | 0.369 | 0.29488697 | 20.08% | 0.29591850 | 19.81% |
| worst | quiet | 0.195 | 0.15781721 | 19.07% | 0.15449000 | 20.77% |
| worst | contact | 0.00613 | 0.00488763 | 20.27% | 0.00500619 | 18.33% |
| worst | chain_gaps | 0.329 | 0.26997215 | 17.94% | 0.27506705 | 16.39% |

### dev-1 regime margins (%)

| Regime | Frame | Fast | Quiet | Contacts | Gaps |
|---|---:|---:|---:|---:|---:|
| R1_magnification | 25.31 | 24.32 | 24.02 | 24.79 | 22.59 |
| R2_false_register | 18.54 | 23.69 | 21.01 | 23.45 | 21.58 |
| R3_occlusion | 23.82 | 20.08 | 21.27 | 20.27 | 20.10 |
| R4_fast_exchange | 25.49 | 20.47 | 19.26 | 20.70 | 24.25 |
| R5_skewed_ensemble | 24.07 | 23.76 | 23.65 | 20.84 | 17.94 |
| R6_mixed_precision | 22.22 | 24.63 | 19.07 | 22.42 | 22.78 |

### fresh-1 regime margins (%)

| Regime | Frame | Fast | Quiet | Contacts | Gaps |
|---|---:|---:|---:|---:|---:|
| R1_magnification | 25.18 | 26.51 | 24.37 | 25.62 | 25.34 |
| R2_false_register | 17.69 | 23.07 | 20.77 | 21.68 | 23.40 |
| R3_occlusion | 22.19 | 19.81 | 23.57 | 18.33 | 16.39 |
| R4_fast_exchange | 25.08 | 22.96 | 21.34 | 22.54 | 22.41 |
| R5_skewed_ensemble | 24.58 | 25.21 | 21.92 | 20.69 | 20.27 |
| R6_mixed_precision | 22.57 | 27.10 | 22.39 | 24.91 | 26.16 |

Across both suites the ten binding reductions per suite have 16.39% to 21.13% headroom. Across all 60 regime and axis combinations, including easier regimes, the range is 16.39% to 27.10%.


## Reproduction and limits

The task hash manifest in evidence/r1/freeze.sha256 predates the validation seed draw. The fresh run changes only the private entropy base from 138450373265 to 1400850564103055341 in a temporary copy. All 384 cases are regenerated. Both oracle repeats agree exactly on every recorded case metric within each suite. The verifier also checks both returned fields after 383 intervening calls. The slowest complete test.sh wall time gives 8.29× margin against 600 s. Runtime includes startup and scoring. All runs used the required ARM64 tag, two CPUs, four library thread limits of two, no network and a 3 GiB cgroup.

The winning code was independently rebuilt from the saved editing script and matched both installed Python files byte for byte. See evidence/r1/replay.sha256. Run ./validate from this directory to reproduce the Docker checks. Each final run in evidence/r1 has results.json, reward.txt and run.log. The pilot and scale runs are development diagnostics using provisional thresholds or code. The original 48-case-per-regime validation draw showed surplus slack in individual regime cells and was reclassified as calibration data. The final protocol uses 64 cases per regime, tighter individual ceilings and an independent new seed. The earlier runs are retained under evidence/calibration. One early pose-fit pilot exposed a centroid reduction bug that was fixed before the freeze. The private physics check independently recomputed all five scores for one case in each regime, verified perfect truth scores and rejected reflected assemblies. The shared verifier process is for cooperative evaluation and does not provide adversarial sandboxing. The anonymity and pinned-source checks are in audit.py. No new frontier-model trial was run. Prior B and C reports cover Round 0 only.
