# Mixed EEG and MEG telemetry repair

## Execution and scope

The paper and pinned source map are in PROVENANCE.md. The 256 Hz, two-second phantom varies the geometry and orientation of 16 sources and 64 sensors. Scalp potentials, axial differences and magnetic responses are type centered. Sixteen sensors are absent. Delayed acquisition, unknown sample-wise type references, erasures and contact faults affect the observed channels. The task measures synthetic reconstruction and coding quality. It makes no patient-level claims.

The worker assembles just the two methods into the frozen modules and runs as nobody. The calibrated two-head ForwardSolution supplies L through device.field. BackWardSolution.recover implements the physical inverse in the upstream class. The untrained backward attention projections are unused. RVQ.pack starts and finishes with the real residual encoder and the independent receiver decodes the words with the installed codebooks. The grader directly computes the waveform, periodic Hamming magnitude and first-difference losses. The separate Docker checks verified numerical agreement with losses.py, the signed attention map, spectral support and bit ordering.

## Repairs

* The inverse starts from reference-centered block second differences. After two continuous variance updates it integrates clean and faulted block likelihoods over zero and 0.5 through 2.0. A whitened cosine basis preserves zero-power bins. Weighted projection removes references at each sample. The adjoint accumulates clamped delays even across erasures. Frequency-specific spatial Gram blocks precondition the masked solve.
* The encoder solves a global multiple-choice knapsack with source field energy and temporal costs. It reprices all depths twice using cross-source and interpacket errors. For each fixed allocation, a triangular lattice search keeps up to 32 paths. It reevaluates them against absolute field and adjacent-difference errors, including the current code as an option. Alternating time parity avoids simultaneous changes to both ends of one edge. The global allocation is exact for each cost table. The overall discrete search is approximate.
* The original oracle missed three heavy-fault checks. On the identical six recordings, source RMS changed from 0.15727 to 0.04839, missing-field RMS from 0.14447 to 0.04154 and decoded field MAE from 0.18763 to 0.13950. The repaired oracle passed the original limits before calibration. The recovered scalar control also passed them, with pooled field MAE 0.16786 and difference MAE 0.21644. These comparisons are recorded in joint_trial.json and scalar_trial.json.
* The original missing-field limits gave the repaired inverse 33.0% pooled and 36.4% worst-regime headroom. The final contract tightens both reconstruction limits and the spectral and temporal limits. Both field MAE limits remain unchanged. The contract also states the existing worker time, memory and repeat tolerances. Only threshold constants changed in the independent grader. The generator, physical scales, sample counts, test families, reduction, worker and mandatory checks are unchanged. See grade-before.py and contract-before.md in repair/.

## Verification

The authorized ARM64 image was built with the task-specific dev tag. Manual runs used two CPUs, a 3 GiB cgroup limit, no network or GPU, and two threads for OpenBLAS, OpenMP, MKL and Torch. The fixture and solver need no learned checkpoints. The 600-second Harbor timeout includes startup. The table reports verifier elapsed seconds and whole-container cgroup peaks. Every pair matched exactly across all 65 regime and five pooled values.

Development uses base 217000. Exploratory validation used 38240121. The solver hashes in freeze.sha256 were recorded before drawing the first stress base 307394561. Both runs passed. The preliminary worst-regime margins of 15.17% and 25.05% on the two reconstruction axes prompted recalibration. 

The second stress base 106417880 passed twice. The local absent-field constraint had 26.13% headroom on that set, with a binding pooled margin of 23.13%. I tested a 0.076 local limit. It left only 13.44% margin on the next independent draw. I therefore restored the prior 0.0785 value and reran the holdout twice. The result is byte-identical to the task frozen before either of these last two draws (before-local.sha256 and final.sha256). This is a solver holdout. The results informed the choice between limits. All stress margins below use the shipped thresholds. The solver was never adjusted using these draws. 

The private run.sh substitutes only the seed base, including the probe and edge offsets. Each scored suite uses 13 regimes of six recordings each. No recording is dropped.

The independent final holdout base is 617804756.

| Run | Checks | Reward | Seconds | Timeout ratio | Worker MiB | Cgroup MiB |
|---|---:|---:|---:|---:|---:|---:|
| Role B development 1 | 82/82 | 1.0 | 31.688 | 18.9× | 574.9 | 650.9 |
| Role B development 2 | 82/82 | 1.0 | 29.464 | 20.4× | 569.4 | 650.8 |
| First stress 1 | 82/82 | 1.0 | 31.765 | 18.9× | 574.5 | 650.3 |
| First stress 2 | 82/82 | 1.0 | 32.949 | 18.2× | 572.0 | 650.7 |
| Second stress 1 | 82/82 | 1.0 | 34.983 | 17.2× | 575.5 | 649.0 |
| Second stress 2 | 82/82 | 1.0 | 28.113 | 21.3× | 570.1 | 649.8 |
| Final holdout 1 | 82/82 | 1.0 | 37.664 | 15.9× | 576.1 | 651.7 |
| Final holdout 2 | 82/82 | 1.0 | 45.491 | 13.2× | 576.1 | 649.8 |

## Error margins

Headroom is 100 times one minus the unrounded error divided by its ceiling. Each local entry is the maximum over the 13 means, each of which uses six recordings. The smaller of the pooled and local percentages is binding for that axis.

| Suite | Error | Pool limit | Mean | Margin | Local limit | Worst | Error | Margin |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Role B development | rms_z | 0.0645 | 0.051775 | 19.73% | 0.0818 | R13 | 0.062195 | 23.97% |
| Role B development | rms_h | 0.0575 | 0.045885 | 20.20% | 0.0785 | R12 | 0.063883 | 18.62% |
| Role B development | mae_p | 0.172 | 0.139390 | 18.96% | 0.182 | R07 | 0.144141 | 20.80% |
| Role B development | mae_f | 0.0975 | 0.078680 | 19.30% | 0.104 | R09 | 0.083327 | 19.88% |
| Role B development | mae_d | 0.208 | 0.167724 | 19.36% | 0.218 | R01 | 0.172954 | 20.66% |
| First stress | rms_z | 0.0645 | 0.052503 | 18.60% | 0.0818 | R13 | 0.067019 | 18.07% |
| First stress | rms_h | 0.0575 | 0.046605 | 18.95% | 0.0785 | R12 | 0.059961 | 23.62% |
| First stress | mae_p | 0.172 | 0.140372 | 18.39% | 0.182 | R01 | 0.144994 | 20.33% |
| First stress | mae_f | 0.0975 | 0.079315 | 18.65% | 0.104 | R01 | 0.083698 | 19.52% |
| First stress | mae_d | 0.208 | 0.169233 | 18.64% | 0.218 | R02 | 0.177769 | 18.45% |
| Second stress | rms_z | 0.0645 | 0.051126 | 20.74% | 0.0818 | R05 | 0.063051 | 22.92% |
| Second stress | rms_h | 0.0575 | 0.044198 | 23.13% | 0.0785 | R12 | 0.057991 | 26.13% |
| Second stress | mae_p | 0.172 | 0.139370 | 18.97% | 0.182 | R05 | 0.145739 | 19.92% |
| Second stress | mae_f | 0.0975 | 0.078684 | 19.30% | 0.104 | R09 | 0.083733 | 19.49% |
| Second stress | mae_d | 0.208 | 0.167816 | 19.32% | 0.218 | R02 | 0.176618 | 18.98% |
| Final holdout | rms_z | 0.0645 | 0.052848 | 18.07% | 0.0818 | R13 | 0.064031 | 21.72% |
| Final holdout | rms_h | 0.0575 | 0.045720 | 20.49% | 0.0785 | R12 | 0.065784 | 16.20% |
| Final holdout | mae_p | 0.172 | 0.140645 | 18.23% | 0.182 | R09 | 0.147802 | 18.79% |
| Final holdout | mae_f | 0.0975 | 0.079391 | 18.57% | 0.104 | R09 | 0.086559 | 16.77% |
| Final holdout | mae_d | 0.208 | 0.169098 | 18.70% | 0.218 | R09 | 0.178974 | 17.90% |

## Hard checks

| Requirement | Development | Final holdout |
|---|---:|---:|
| Frozen code, assembly and execution | 4/4 | 4/4 |
| Shape, finite currents, absolute peak at most 10, prefix legality and budget | Pass | Pass |
| Unchanged inputs, silence and deterministic isolation | Pass | Pass |
| Unscored edge probes | 3/3 | 3/3 |
| Pooled plus local comparisons | 70/70 | 70/70 |
| Worker RSS at most 3072 MiB | Pass | Pass |

The packet ceiling is exact. There is no credit for unspent bytes. The independent checks in repair/checks.log covered 1024, 1104, 1180 and 1206 optional bytes at capacity and rejected nine malformed outputs. The public smoke returned (16, 32) and (16, 4, 4) before and after solving.

## Mechanical controls

All controls ran with the same scoring code as the final oracle. The unmodified and standalone controls yield identical scores because the worker ignores the standalone file. The static control uses type-centered ridge per delivered mask. The strong control uses the full delayed inverse, spectral prior, reference projection, sample Huber IRLS and exact field-energy and slope weighted prefix knapsack. The warm version adds robust initialization and spatial block preconditioning. The group Huber control uses the joint oracle codec. The recovered scalar control keeps the oracle inverse and exact scalar knapsack to isolate encoder quality.

| Control | Reward | Passed | Failed | Multi-axis regimes | RMS Z | RMS H | MAE P | MAE F | MAE Δ | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 12 | 70 | 13 | 1.000319 | 1.092252 | 2.257153 | 0.433732 | 0.351929 | 7.677 |
| standalone_bypass | 0.0 | 12 | 70 | 13 | 1.000319 | 1.092252 | 2.257153 | 0.433732 | 0.351929 | 6.200 |
| decoupled_or_static | 0.0 | 12 | 70 | 13 | 0.545411 | 0.530978 | 0.395633 | 0.215980 | 0.457234 | 11.517 |
| strong_competent_baseline | 0.0 | 33 | 49 | 12 | 0.147436 | 0.130692 | 0.183448 | 0.102720 | 0.221586 | 27.234 |
| recovered_scalar | 0.0 | 75 | 7 | 0 | 0.051775 | 0.045885 | 0.167856 | 0.096916 | 0.216435 | 13.493 |
| warm_huber | 0.0 | 41 | 41 | 12 | 0.121588 | 0.108315 | 0.178023 | 0.100571 | 0.219833 | 20.385 |
| group_huber | 0.0 | 58 | 24 | 10 | 0.104285 | 0.092470 | 0.147326 | 0.081442 | 0.170085 | 33.159 |

The strong control exceeded two or more limits in 12 regimes (R01, R02, R03, R04, R05, R06, R07, R08, R10, R11, R12, R13). The recovered scalar control failed the pooled difference limit and the local difference limit in R01, R02, R07, R09, R10, R13.

## Reproduction and audit

Use repair/run.sh NAME for development, repair/run.sh NAME oracle 617804756 for the holdout and repair/run.sh NAME CONTROL for each directory in a-controls/. The final logs use final1, final2, release1, release2 and final_CONTROL, except warm_huber and group_huber which use the control name alone. Private artifacts stay outside the task. The only public smoke test checks shape. PUBLIC-HANDOFF.md records all 11 visible file digests. The complete task scan includes the hidden worker, verifier and solution. Both original license notices remain intact.

Harbor 0.28.0 independently ran the oracle through the Docker environment. It earned 1.0 with 82/82 checks in 39.774 verifier seconds. The 65 regime results match the direct Docker trials exactly.
