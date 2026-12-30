# Role A · Round 1 · Pressure challenge

## What changed

One calibrated rPPG instrument follows a registered phantom through three consecutive 300-frame recordings. A run starts unloaded, steps to compression, then undergoes repeated release and reloading. The spatial deadlines report resting gain, equilibrium compressed gain and fractional one-second recovery, respectively. Each block also requires a new drive waveform. An error in the unloaded report persists during both later blocks. Compression occupancy survives frame loss and the two acquisition boundaries. The pulse filter and camera persistence operate at different points in the optical path. A time-varying flux-conserving footprint mixes neighboring linear intensities after occlusion.

This is a controlled, synthetic measurement task. It makes no clinical validation claim. The upstream checkout remains pinned at 2a2e5cb09f864aed2c0345a438bd989ca146e3af. See PROVENANCE.md for the source correspondence. The two public modules and flat calibration are unchanged from Round 0. The independent upstream parity replay in round1/audit.log checks the spatial operator, reconstructed waveform, query logits and commitment loss. Both the starter and installed oracle complete the same single-block smoke check. The public image contains no private simulator, seed, validation data or solver. PUBLIC-HANDOFF.md contains the nine public SHA-256 values.

## Measurement and verification

The isolated worker receives one block per transaction. The parent reads all 428 float64 outputs before sending the next input. Each run gets a new spatial object and uses read-only sensor buffers. The parent checks protected sources and recalculates each gate and each codec readout with its own pristine imports. Its replay consumes the three committed maps and decoded waveforms in acquisition order. The physical order and range checks apply to all 48 tissue sites on every run. Neither a constant pulse nor a single heart-rate prediction satisfies the measurement interface.

Each of six regimes has six runs. They cover respiratory modulation, pulse acceleration with sensor memory, changing focus in structured light, correlated color, shadows on passive patches and combined stress. For each axis, the parent checks the worst of the six complete runs and the worst of the three acquisition stages, combining that worst subgroup error with the mean over the regime at weights of one third and two thirds respectively. This protects both a difficult individual and a systematic error affecting the same stage across subjects. A separate pooled mean covers all 108 blocks. The 83 checks comprise four source checks, one inference check, 36 physical predicates, 36 regime limits and six pooled limits. Grading is binary.

The reference solution inverts spatial redistribution, separates spectral components and estimates the field with robust site and frame fits. It carries prior gain measurements and the compression state into subsequent fits. The compression fit checks for incoherent illumination leaking into the estimated site gains. The release fit propagates a derivative of pressure occupancy through the camera model. A variable-phase harmonic fit includes both temporal filters. The temporal method pools site corrections through the measured spatial gate. At high camera persistence, a large residual spectral shift triggers a second search with a wider neighborhood and a stronger timing term. It retains the candidate with the smaller measured mean absolute rate shift. It evaluates discrete code changes against waveform error, slope, local spectral displacement and code cost, then optimizes a realizable input to the fixed encoder. There is no keyed branching or simulator access.

## Winning strategy and controls

The archived trial ended in KsXHkF9. Its submission was recovered from the recorded write and edit commands by round1/recover.py using pristine archived spatial.py and pulse.py in a scratch directory. The final four source files are preserved in a-controls/r0_winner. Its solve.sh copies them without adapting either method. The replay on the old task reproduced **all 214 check records exactly**, including every numeric value, for reward 1.0. Compare round1/r0-replayed.json and round1/original.log with the trial using round1/check-original.py. This verifies recovery independently of the original narrative.

The strong control is the full pressure-aware development estimator with both filters, optical unmixing, joint harmonic fitting, per-site refill sensitivities and 65 smooth timing candidates evaluated through the hard decoder. The decoupled control uses chromatic projection, reference subtraction, a pulse-band filter and static per-block amplitude regression. The standalone control supplies a spatially independent normalized color projection and band-pass estimate through both real methods with a uniform gate. Nop runs the shipped green-channel baseline. Each implementation is installed in a fresh network-disabled two-CPU, 4 GiB container.

| Implementation and sweep | Reward | Pass | Fail | Regimes with numerical failures | Worker s | Total s | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle dev | 1.0 | 83 | 0 | 0 | 71.76 | 78.54 | 1172256 |
| oracle blind | 1.0 | 83 | 0 | 0 | 73.38 | 82.69 | 1391688 |
| oracle fresh | 1.0 | 83 | 0 | 0 | 65.56 | 72.69 | 1167120 |
| oracle unseen | 1.0 | 83 | 0 | 0 | 61.54 | 68.89 | 1168612 |
| oracle holdout | 1.0 | 83 | 0 | 0 | 83.47 | 90.25 | 1184788 |
| oracle qualification | 1.0 | 83 | 0 | 0 | 58.77 | 65.66 | 1189308 |
| oracle postfreeze | 1.0 | 83 | 0 | 0 | 61.52 | 71.67 | 1175912 |
| oracle independent | 1.0 | 83 | 0 | 0 | 68.06 | 72.06 | 1166100 |
| oracle dev-repeat | 1.0 | 83 | 0 | 0 | 71.64 | 78.4 | 1166572 |
| oracle postfreeze-repeat | 1.0 | 83 | 0 | 0 | 66.76 | 76.64 | 1174804 |
| oracle fresh-repeat | 1.0 | 83 | 0 | 0 | 79.47 | 88.53 | 1174728 |
| oracle unseen-repeat | 1.0 | 83 | 0 | 0 | 73.04 | 81.81 | 1168932 |
| oracle holdout-repeat | 1.0 | 83 | 0 | 0 | 75.85 | 84.63 | 1391576 |
| oracle qualification-repeat | 1.0 | 83 | 0 | 0 | 75.86 | 86.0 | 1168540 |
| oracle blind-repeat | 1.0 | 83 | 0 | 0 | 71.54 | 78.44 | 1176704 |
| oracle independent-repeat | 1.0 | 83 | 0 | 0 | 83.94 | 91.13 | 1179724 |
| r0_winner dev | 0.0 | 37 | 46 | 6 | 100.06 | 103.52 | 1330040 |
| strong_competent_baseline dev | 0.0 | 75 | 8 | 6 | 14.62 | 16.72 | 1156080 |
| decoupled_or_static dev | 0.0 | 5 | 78 | 6 | 2.46 | 5.27 | 1130032 |
| standalone_bypass dev | 0.0 | 41 | 42 | 6 | 3.12 | 5.61 | 1156816 |
| nop dev | 0.0 | 41 | 42 | 6 | 1.9 | 4.31 | 1066068 |
| shared_recovery dev | 0.0 | 57 | 26 | 6 | 25.91 | 28.32 | 1160444 |

## Binding errors

For each axis the regime entry is the largest of its six regime checks. Each percentage equals 100 × (1 − value / ceiling). Hard interface and physical predicates have no percentage margin. Exact values and easier regimes are in the receipts.

| Scope | Axis | Ceiling | Development | Margin | Validation | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | wave | 0.13 | 0.10634990 | 18.19% | 0.10077396 | 22.48% |
| Pooled | slope | 0.281 | 0.23705383 | 15.64% | 0.21829689 | 22.31% |
| Pooled | rate | 0.07 | 0.05634921 | 19.50% | 0.05555556 | 20.63% |
| Pooled | tokens | 0.124 | 0.09892483 | 20.22% | 0.09779755 | 21.13% |
| Pooled | map | 0.048 | 0.03769187 | 21.48% | 0.03732275 | 22.24% |
| Pooled | field | 0.59 | 0.48397244 | 17.97% | 0.46201912 | 21.69% |
| Worst regime | wave | 0.1515 | 0.12247344 | 19.16% | 0.12363225 | 18.39% |
| Worst regime | slope | 0.335 | 0.27564835 | 17.72% | 0.28034398 | 16.32% |
| Worst regime | rate | 0.0922 | 0.07222222 | 21.67% | 0.06931217 | 24.82% |
| Worst regime | tokens | 0.1444 | 0.11413922 | 20.96% | 0.12172884 | 15.70% |
| Worst regime | map | 0.0758 | 0.05773704 | 23.83% | 0.05750486 | 24.14% |
| Worst regime | field | 0.69 | 0.57902273 | 16.08% | 0.55087283 | 20.16% |

### Range across all sweeps

The margin on each binding limit uses the largest observed error on that limit across all eight sweeps. The right column reports the extra room on the easiest sweep. No intermediate results are rounded in the checks.

| Scope | Axis | Largest observed error | Binding margin | Easiest sweep margin |
|---|---|---:|---:|---:|
| Pooled | wave | 0.10634990 | 18.19% | 22.48% |
| Pooled | slope | 0.23705383 | 15.64% | 23.72% |
| Pooled | rate | 0.05753968 | 17.80% | 23.85% |
| Pooled | tokens | 0.10163121 | 18.04% | 21.13% |
| Pooled | map | 0.03861776 | 19.55% | 22.24% |
| Pooled | field | 0.48397244 | 17.97% | 21.80% |
| Worst regime | wave | 0.12793971 | 15.55% | 23.44% |
| Worst regime | slope | 0.28034398 | 16.32% | 26.17% |
| Worst regime | rate | 0.07804233 | 15.36% | 25.11% |
| Worst regime | tokens | 0.12226574 | 15.33% | 23.05% |
| Worst regime | map | 0.06429716 | 15.18% | 24.29% |
| Worst regime | field | 0.57902273 | 16.08% | 23.05% |

The unmodified prior winner finished all 108 blocks. It failed every pooled and every regime limit, plus four run-level physical predicates. Its pooled tissue-field error was 3.156808 and its pooled recovery/gain error was 1.021153. The strong control met all physical checks and the five other pooled limits. Its ventilation code error also exceeded its regime ceiling. It failed the pooled rate limit with 0.106878 bpm and the rate limit in all six regimes. The extra shared_recovery ablation used the earlier full codec search and one common robust recovery update across tiles. It failed in every regime and reached 1.269140 density units of pooled field error. None of the control rewards depend on missing submissions, timeouts, damaged source files or rejected array formats.

## Calibration history

* Pilot work used development seeds 82094513 and 11042062. The acquisition protocol was reduced from nine runs per regime to six balanced runs per regime for runtime margin on the shared ARM64 host. All six regimes include two slow, two intermediate and two rapid runs. Each key regenerates the phantom, timing, masks, spectral coefficients, load transitions and sensor faults. No generated block is rejected by model performance.
* A preliminary sweep with 276212036698492 missed the old peak map check at 0.189121 versus 0.187. The old score mixed scaled refill fractions with gains. The new physical unit for block 2 measures gain restored after one second, using the true gain span. The joint field still depends on the entire reported trajectory. For each axis the regime check now combines the worst run with the regime-wide burden. Both changes were made before drawing the next validation key. The earlier result and rules are retained in round1/before.
* The next validation key was 2536675042316737. Both development and validation passed all 83 checks. The next revision tightened local rate from 0.072 to 0.070 pooled and from 0.113 to 0.107 per regime. The pre-tightening checks are in round1/qualified. These two sweeps informed calibration.
* A further holdout, 3672955783856779, exposed noisy extrapolation from passive patches at the field edge during compression. The earlier reference solution missed one map limit at 0.091958 versus 0.090. See round1/legacy/oracle/holdout. The repair estimates the coherent component of the measured illumination and corrects compressed-gain bias when the projected discrepancy exceeds the background variation. It changed only solution/reconstruction.py. The evaluation rules, ceilings, model, and acquisition code remained frozen. Compare round1/legacy/release.sha256 with round1/peak-check/release.sha256.
* The repaired algorithm was frozen before drawing 3784774111088193. It passed all five sweeps. The old worst-run check still gave unstable calibration margins. For example the most demanding map limit had 12.22% margin on the earlier edge case and 29.43% on this sweep. The revised regime statistic measures both the worst complete run and the worst stage across runs. It uses their maximum alongside the regime mean. The six regime limits and pooled slope limit were calibrated again on those five sweeps. The change keeps all individual physical constraints. Inputs, oracle, model, block errors and controls are unchanged from round1/peak-check. The key in round1/postfreeze-seed was drawn only after the public, oracle and verifier hashes for that version were recorded.
* Key 7458629339127462 also passed 83/83 on the first attempt. It exposed headroom outside the requested interval under equal weighting of regime and peak subgroup. The release gives two thirds to the regime mean and one third to its worst subgroup and recalibrates the six corresponding limits. No oracle, waveform, camera, truth, timing, pooled threshold, subject count or hidden input changed. Compare round1/equal/release.sha256 with round1/release.sha256. The previous and final versions scored the same six sweeps. Both of those keys were unseen by that reconstruction method at first evaluation. All six informed the final ceiling calibration.
* A subsequent independent seed 7157680831054898 scored 1.0 twice with identical results. The combined-stress local-rate margin was only 10.76%. The verifier and ceilings stayed fixed. High sensor memory attenuates timing information, and a wider readout search helps compensate when the observed spectral error remains large. The change to the reference method is visible against round1/timing/orig.py. The earlier receipts are in round1/initial-lock. All seven sweeps were rerun with the revised solution.
* Final blind validation used 3655831241308904, drawn after the last change to solution/reconstruction.py and checksum verification of the complete release. There were no further changes to the task or ceilings. Both replays passed 83/83 with identical output bytes and case records. The validation column above is this final blind sweep.

## Verification and limitations

Across 16 oracle jobs, all eight pairs produced identical SHA-256 digests of the raw numeric returns and identical case records within each pair. Every implementation completed all 108 blocks. For the released oracle the slowest inference took 83.941 s of 500 s, a 5.95× margin. The longest full verification took 91.128 s of 600 s, a 6.58× margin. Maximum sampled aggregate RSS was 1,391,688 KiB. Sampling can miss short excursions and double count shared pages. The interface is block-causal, with full access to a single ten-second block. It makes no claim of frame-by-frame processing. The parent enforces the instrument interface, not general container security against root.

For the twelve binding pooled and worst-regime limits across all eight sweeps, margins ranged from 15.18% to 19.55%. Every development margin was between 15.64% and 23.83%. Some individual sweeps had extra room on particular regime limits. On the final blind sweep rate had 24.82% and map had 24.14%. Across all sweeps the highest such figure was 26.17% for slope on the independent sweep. There are no pooled or worst-regime margins below 15% or above 28%. Individual easier regimes are reported in full in the JSON receipts. These finite sweeps cannot guarantee the same distribution of margins on arbitrary future inputs.

Reproduce with bash round1/release.sh from the private authoring directory. It verifies the complete task tree, builds only bmebench-a-bme-120-ieeejbhi-codephys-robust-video-bas:r1, runs the checks and removes the image. The canonical results for this round are in a-controls/<implementation>/<sweep>/results.json with adjacent reward.txt and run.log. Old authoring and B/C receipts predate this round. round1/verify.py independently checks all regime and pooled reductions against the public table, reward, deterministic pairs, case counts, resource margins and control coverage. Its output is round1/audit-metrics.log. round1/physics.log records perfect target replay and perturbations of prior gain and release values. round1/cleanup.log confirms removal of the Docker tag.
