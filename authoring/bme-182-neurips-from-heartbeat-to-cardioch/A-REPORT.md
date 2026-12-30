# Round 2 engineering report

The unchanged Round 1 winner went from 64/64 and reward 1.0 on the archive to 22/64 and reward 0.0 here. Its only failures were the 36 individual accuracy checks and six pooled checks. The updated oracle passed 64/64 twice on development data and twice on a fresh stream. Scores and physical extrema were identical across each pair. All six negative controls failed.

## System boundary

The two function signatures, calibrated encoder, geometry and 12 × 600 input format remain intact. The task keeps the original three-scale timing descriptor and Fourier embedding in the forward and scoring paths. The reference-relative II clock still drives the 50-frame motion when II is missing. The local upstream pin and license are in PROVENANCE.md. Running prove.py confirmed both extracted methods have identical executable syntax trees to the pinned implementation. The collar, two-path signal electronics, timing of the acquisition, load dynamics and work model are custom engineering extensions. No clinical performance or patient safety claim follows from the phantom.

Each scored profile consists of 40 independent concurrent rigs for 20 ticks. The full evaluation scores 4,800 beats, 34,560,000 potential voltage readings, 307,200 phase-encoded tissue readings and 46,080,000 vertex positions. It also runs two short stress streams in both orders. Each tick is generated only after the previous two worker calls and their scoring have returned. A previous prediction cannot be changed. Reverse replay tests for cross-run state leakage. Separate processes, initialization checks, audit hooks and workspace snapshots protect the submission protocol. They do not provide containment against malicious code running as root.

The rotating collar retains one of seven positions across locked ticks. The folded optical measurements exist only on unlock. An index change simultaneously moves electrode territories and probe vertices, rotates the frame of the lead artifact and loads an eccentric cable. Electrode load persists after movement and through independent rhythm and fixture resets. The voltage buffer adds a delayed channel-specific path before noise and outages. An incorrect commit affects current fields, the next voltage difference and a per-vertex history of dissipated work. The two triangles of each of 168 surface panels must maintain positive orientation relative to rest, in addition to the coefficient, cyclic step and displacement bounds.

The oracle fits the direct and delayed pulses jointly under colored noise. At an unlock it considers the periodic lateral fits for each candidate index, refines competing locations under a Gaussian and uniform mixture and retains the selected index. It propagates a 31-dimensional state with signed cable impulse, uncertainty in translation and viscoelastic loading. It combines the contact-fault hypotheses with the nonlinear projections, recalculating the actual phase as the estimate changes. No test module, seed or hidden calibration is used in the solution.

## Instrument checks

The private mechanism run checks the optical sign using complex planar rotation, the cable impulse, both renderers, identity errors, work on perturbed trajectories, folded ranges and rejection of a panel whose complementary triangle alone has reversed. On the development run, the oracle made one wrong index assignment among 4,800 beats. The first three ticks of each profile supplied the phase and tag ablations. The log below is from results/r2/gate_mechanism/log.

```
mechanism seed=618433179325
beats 4800 unlocks 1720 index errors incl holds 1
phase ablation position RMS mm 0.6347986136010819
registration effect tags RMS mm 1.4035416073581868
carrier vs fixture RMS mm 0.6783420453005568
fringe fit lateral error RMS mm 0.09377983310990734
reference equivalence, identity score, fold bounds, orientation rejection and clock passed
```

## Controls

The 13 workspace-edit steps of the successful trial were replayed on the archived starter. The three modules, original Harbor results, reconstruction script and hashes are in a-controls/r1_winner. Replaying the modules on the archive took 202.730 seconds. The entire metrics object including stress results matches the trial exactly. The new task uses the same submitted files without adaptation.

Each line uses its own disposable, offline ARM64 Docker container. Results are in results/r2/gate_NAME/verifier. A dash means execution stopped at the untouched starter. The six numeric columns are pooled errors in contract order.

| Name | Reward | Passed | Regimes missing accuracy | Seconds | Voltage | Change | Delay | Position | Work | Area |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 64/64 | 0 | 96.811 | 0.008155636 | 0.009628318 | 1.368407 | 0.167087 | 63.15361 | 0.006324327 |
| dev2 | 1.0 | 64/64 | 0 | 101.723 | 0.008155636 | 0.009628318 | 1.368407 | 0.167087 | 63.15361 | 0.006324327 |
| fresh1 | 1.0 | 64/64 | 0 | 112.674 | 0.008051059 | 0.009587603 | 1.360899 | 0.1675031 | 63.89396 | 0.00633362 |
| fresh2 | 1.0 | 64/64 | 0 | 98.786 | 0.008051059 | 0.009587603 | 1.360899 | 0.1675031 | 63.89396 | 0.00633362 |
| r1_winner | 0.0 | 22/64 | 6 | 450.509 | 0.06645081 | 0.03238983 | 9.411789 | 0.8472477 | 445.4791 | 0.03221347 |
| strong_competent_baseline | 0.0 | 40/64 | 6 | 91.988 | 0.01665265 | 0.02349366 | 2.347653 | 0.1983418 | 66.39089 | 0.007574371 |
| equilibrium | 0.0 | 57/64 | 6 | 120.56 | 0.01073009 | 0.01146728 | 1.631091 | 0.1727047 | 63.91154 | 0.006551292 |
| decoupled_or_static | 0.0 | 26/64 | 6 | 96.375 | 0.01944388 | 0.02321122 | 2.624185 | 0.2260949 | 80.32675 | 0.008604925 |
| standalone_bypass | 0.0 | 63/64 | 0 | 121.811 | 0.008155636 | 0.009628318 | 1.368407 | 0.167087 | 63.15361 | 0.006324327 |
| nop | 0.0 | 5/6 | — | — | — | — | — | — | — | — |

The competent baseline retains the full optical fit, two-path frontend and joint nonlinear temporal motion update, replacing the contact likelihood with graduated heteroscedastic Huber regression. It passed the pooled position, work and area tests. It failed voltage, voltage change and delay in all six profiles. The equilibrium variant retains the full contact likelihood and models reseating as an isotropic shock of matched average variance. Its only misses were voltage in the pool and all six profiles. This ablation isolates the impact of tracking signed loading at reseating. The static estimator retains collar history and the correct unconditional continuous-state prior. It does not carry forward continuous observation updates. The standalone application returns exactly the oracle metrics via re-exports and fails only the required encoder source boundary. The untouched starter raises NotImplementedError.

## Margins and repeatability

The first held-out run scored 1.0 but gave only 14.65% delay margin in the 186-sample profile and 13.08% work margin at 174. I included that run in calibration and froze the revised limits before drawing a new seed. The earlier task snapshot is in results/r2/initial-freeze. Only the profile and pooled ceilings in the contract and scorer changed between these two builds. The first held-out seed is recorded in calibration_seed. Pilot runs include intermediate failures under earlier models, audit placement and limits. In particular importing PyTorch under the submission hook had incorrectly counted framework startup as a subprocess. Framework initialization now precedes the audit hook in both workers. The audit still includes candidate import.

The frozen task uses development seed 618433179325. Seed 4327752259649383 was drawn after the final build and changes the entire latent and observation stream without changing the calibrated hardware bank. The seed substitution in the private driver affects only MASTER_SEED in a disposable copy of regimes.py. Both streams run through the same six acquisition profiles. No validation score enters the estimator. The checks establish repeatability on these streams. Performance on arbitrary other seeds is unguaranteed.

A margin is 100 × (1 − error / ceiling). The two binding values for each axis are its pooled margin and the smallest margin across the six profiles. This is the Round 1 reporting convention. They range from 15.494% to 20.306%. Across every individual check, margins range from 15.494% to 24.930%. Some nonbinding profile margins exceed 24% and none exceed 28%. All pooled ceilings are below the arithmetic means of the corresponding profile ceilings, so either level can independently reject a submission. Integrity, orientation and hard displacement bounds are invariants. Runtime and memory are measured separately below.

| Axis | Pooled ceiling | Dev error | Fresh error | Dev pooled % | Fresh pooled % | Dev tightest % | Fresh tightest % |
|---|---:|---:|---:|---:|---:|---:|---:|
| voltage | 0.00994 | 0.008155636 | 0.008051059 | 17.951 | 19.003 | 17.707 | 19.784 |
| voltage_change | 0.01174 | 0.009628318 | 0.009587603 | 17.987 | 18.334 | 18.443 | 18.900 |
| delay | 1.659 | 1.368407 | 1.360899 | 17.516 | 17.969 | 17.285 | 18.002 |
| position | 0.2042 | 0.167087 | 0.1675031 | 18.175 | 17.971 | 19.304 | 20.306 |
| work | 77.5 | 63.15361 | 63.89396 | 18.511 | 17.556 | 15.494 | 17.255 |
| area | 0.007726 | 0.006324327 | 0.00633362 | 18.142 | 18.022 | 19.242 | 20.149 |

### Development by profile

Cells contain raw error and headroom in percent. Rounding is for presentation.

| tp | Voltage | Change | Delay | Position | Work | Area |
|---|---:|---:|---:|---:|---:|---:|
| 176 | 0.00743463 (20.06%) | 0.00845332 (19.26%) | 1.24489 (20.45%) | 0.162258 (21.50%) | 61.5974 (21.23%) | 0.00615835 (21.60%) |
| 186 | 0.00853375 (17.71%) | 0.00965634 (18.44%) | 1.33963 (21.52%) | 0.165231 (21.06%) | 65.6083 (17.89%) | 0.00601022 (21.30%) |
| 168 | 0.00834174 (23.54%) | 0.0103961 (22.47%) | 1.43562 (19.98%) | 0.159256 (20.61%) | 56.4923 (19.64%) | 0.00627929 (20.42%) |
| 174 | 0.00859623 (20.04%) | 0.0100029 (21.18%) | 1.44925 (21.32%) | 0.17069 (21.16%) | 62.7995 (24.70%) | 0.00633892 (20.98%) |
| 180 | 0.00766778 (18.95%) | 0.00867965 (20.22%) | 1.30359 (17.29%) | 0.182454 (19.30%) | 77.3229 (15.49%) | 0.00654785 (19.24%) |
| 162 | 0.00835969 (23.86%) | 0.0105816 (22.42%) | 1.43745 (21.32%) | 0.162633 (22.26%) | 55.1014 (24.93%) | 0.00661132 (22.08%) |

### Validation by profile

Cells contain raw error and headroom in percent. Rounding is for presentation.

| tp | Voltage | Change | Delay | Position | Work | Area |
|---|---:|---:|---:|---:|---:|---:|
| 176 | 0.00722982 (22.26%) | 0.00821354 (21.55%) | 1.18993 (23.97%) | 0.163981 (20.67%) | 62.1728 (20.50%) | 0.00622379 (20.77%) |
| 186 | 0.00785679 (24.24%) | 0.00938947 (20.70%) | 1.29361 (24.22%) | 0.165209 (21.07%) | 66.1129 (17.26%) | 0.00600413 (21.38%) |
| 168 | 0.00861632 (21.02%) | 0.0104809 (21.84%) | 1.44374 (19.52%) | 0.159867 (20.31%) | 57.7194 (17.90%) | 0.00629418 (20.24%) |
| 174 | 0.00862323 (19.78%) | 0.0102916 (18.90%) | 1.5104 (18.00%) | 0.172381 (20.38%) | 65.1102 (21.93%) | 0.00638146 (20.45%) |
| 180 | 0.00736479 (22.15%) | 0.00844826 (22.35%) | 1.27637 (19.01%) | 0.179961 (20.41%) | 72.2756 (21.01%) | 0.0064743 (20.15%) |
| 162 | 0.00861541 (21.54%) | 0.0107019 (21.54%) | 1.45135 (20.56%) | 0.163619 (21.79%) | 59.9728 (18.29%) | 0.00662386 (21.93%) |

## Resource checks and reproducibility

| Oracle run | Seconds | Speed factor vs 570 s | Sum of VmHWM (MiB) | Memory margin |
|---|---:|---:|---:|---:|
| dev1 | 96.811 | 5.89× | 1827.38 | 15.40% |
| dev2 | 101.723 | 5.60× | 1826.57 | 15.44% |
| fresh1 | 112.674 | 5.06× | 1830.17 | 15.27% |
| fresh2 | 98.786 | 5.77× | 1830.44 | 15.26% |

Across all 9,600 scored beats on the two streams, the largest absolute coefficient was 3.720 or less, the largest excursion was below 17.58 mm, cyclic step stayed below 2.543 mm and both triangles retained positive orientation with minimum dot product above 458 mm⁴.

The slowest run took 112.674 s and left 5.06× against the internal clock. The outer timeout is 600 seconds. Peak summed VmHWM was 1830.44 MiB of 2160 MiB. Both reverse replay differences were zero. The completed oracle runs had zero worker stdout and no audit violations. The launch script applies two CPU cores and all four two-thread environment settings. The test entry point internally defaults to single-threaded libraries. The verifier uses the 4 GiB container budget and runs without network or GPU.

Run python3 check.py here to verify the frozen file digests, public manifest, prior winner equivalence, contract ceilings, margins, rewards and repeat comparisons from saved artifacts. Raw results are in results/r2/gate_*/verifier, the task digest list in results/r2/gate.sha256, the image identity in results/r2/gate-build.log and the archive replay in results/r2/archive. For a new trial from this directory, ./build trial creates the required image and ./verify trial oracle runs the development stream. Supply the validation seed as a third argument to verify with a distinct result name for a validation run. Substitute a control name from a-controls for oracle to exercise that candidate. The archive driver uses the original embedded seeds. All manual launches use disposable named containers with exit traps. The public smoke has a single synthetic interface example and no accuracy distribution.

This handoff is for independent Role B review. The existing B and C reports concern Round 1. This report records Role A Docker measurements only. The earlier A report and controls remain in r1-record.
