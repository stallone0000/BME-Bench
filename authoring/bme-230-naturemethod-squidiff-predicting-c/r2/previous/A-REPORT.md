# Round 1 Role A report

## Scope

The Round 0 B report was read before edits. The archive and the three-method interface are intact. The original winning solver evaluated the correct atlas and smoothed an independent product transition driven by transcript counts. Its two literal patches are in `a-controls/r0_winner`, together with the reconstructed source. `r1/verify_winner.py` checks the patch bytes against the recorded trial, checks both starter modules against the archive and replays the hunks with their context. No adapter or fallback changes the winner.

The pinned semantic encoder, time embedding, reverse sampler, conditional DDIM sampler, engine and synthetic weights remain byte-identical to the previous environment. See PROVENANCE.md and UPSTREAM-LICENSE for the private source mapping. This is a CPU assay reconstruction task in the ARM64 compbio-gpu image. Its samples are related synthetic aliquots. The added metering, residue calibration and barcode uncertainty are benchmark models with no claim of clinical validation.

## Structural changes

* An active lineage spends one irreversible medium unit. Old valve mode, inventory and the whole new activity pattern affect uptake. The normalization changes with the three old states. Exact intermittent and terminal meters constrain the posterior at every recorded prefix.
* A dual-color reader couples old-mode activity to new activity, both valve modes and previous spend. Transcripts come from the calibrated atlas in abundance space. The reader handover has one shared latent bijection, so the pulse evidence for a physical well can change another well’s reconstruction.
* Six scored plates each have nine wells, eight visits, six markers per visit and three possible reader rows per well. The regimes vary switching, retention, depletion, arrest, marker coverage and checkpoint availability. The public smoke test uses only one well and checks shapes, domains and normalization.
* The worker has 2048 MiB peak RSS and 400 seconds within a 600 second verifier. The grader checks protected files, structural edits, execution of the encoder and both clocks, determinism, immutability, atlas error and probability conservation. It runs in a separate process and assumes ordinary benchmark participants. The design assumes trusted root access inside the task container.

## Independent checks

The solution propagates spend, mode and the full lineage triple in blocks of four possible registrations. It keeps residual activity through each pulse likelihood and applies the transposed update for backward evidence. A subset partition over assignments gives the posterior inclusion probability of each registration. Constants omitted from assignment scores cancel because every bijection uses each trace once.

The grader computes cell and mode probabilities as derivatives of log evidence with respect to state-specific log weights. It enumerates the feasible bijections and combines the resulting conditional distributions. A private third calculation in `r1/brute.py` directly lists all 24⁴ paths per well on a two-well, three-visit restricted-support assay and both reader permutations. The first assignment has probability 0.8082095693. Maximum absolute errors against that enumeration were 1.23e-15 or less for both the solution and the grader. The public task contains no solver or grader hints in its smoke test.

## Docker evidence

The manual harness in `r1/run.sh` uses the required Round 1 image tag, automatic removal, signal cleanup, two CPUs, two threads for each specified runtime, no network and a 4 GiB container. The frozen task manifest is `r1/frozen.sha256`. Logs below are under `r1/logs`. Development base seed 1837219 and fresh base seed 1605589009 differ only in the workload generator seed. The latter was drawn after fixing the model, solution, generator and bounds. Both repeated runs on each suite have identical complete regime records and pooled ratios.

| Run | Reward | Checks | Verifier wall s | Worker wall s | Worker MiB | Container peak MiB | Verifier margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 20/20 | 71 | 33.662 | 811.5 | 933.9 | 8.45× |
| dev2 | 1.0 | 20/20 | 68 | 39.078 | 809.09 | 928.4 | 8.82× |
| fresh1 | 1.0 | 20/20 | 86 | 44.649 | 806.71 | 925.8 | 6.98× |
| fresh2 | 1.0 | 20/20 | 54 | 26.491 | 818.4 | 915.2 | 11.11× |

The slowest full verification has 6.98× headroom and the slowest candidate has 8.96×. The wall column uses the shell timer around test.sh including Python startup.

## Continuous scores

Each score is the expected loss under the conditional law of the hidden paths. The limit in raw units is 1.30 times the reference conditional risk per regime, and 1.24 times the mean reference risk for pooling. This keeps intrinsically uncertain plates from dominating a single common absolute ceiling. The denominators come from the separate grader, independent of the submission. These ratios use expected losses over all outcomes compatible with the observations. The state score uses the same clipped logarithm for both sides. A correct posterior is expected to produce ratios near unity. Margins are 100 × (1 − measured ratio / maximum). All 140 continuous comparisons across the four runs lie between 19.3548% and 23.0769%. Binary correctness checks are separate.

| Suite and lock | Expression | Phase | Activity | Capture | State |
|---|---:|---:|---:|---:|---:|
| dev1 pooled_ratios | 1.000000000 (19.35%) | 1.000000000 (19.35%) | 1.000000000 (19.35%) | 1.000000000 (19.35%) | 1.000000000 (19.35%) |
| dev1 max_regime_ratios | 1.000000000 (23.08%) | 1.000000000 (23.08%) | 1.000000000 (23.08%) | 1.000000000 (23.08%) | 1.000000000 (23.08%) |
| fresh1 pooled_ratios | 1.000000000 (19.35%) | 1.000000000 (19.35%) | 1.000000000 (19.35%) | 1.000000000 (19.35%) | 1.000000000 (19.35%) |
| fresh1 max_regime_ratios | 1.000000000 (23.08%) | 1.000000000 (23.08%) | 1.000000000 (23.08%) | 1.000000000 (23.08%) | 1.000000000 (23.08%) |

Raw oracle losses before normalization follow. Full precision numerators, denominators and ratios appear in the logs.

| Suite and plate | Expression MSE | Phase RPS | Activity Brier | Capture Brier | State nats |
|---|---:|---:|---:|---:|---:|
| dev1 switchback | 0.0103135 | 0.314473 | 0.0185421 | 0.0354759 | 0.967927 |
| dev1 trapped_dye | 0.0230763 | 0.452413 | 0.0346942 | 0.115162 | 1.29178 |
| dev1 fast_draw | 0.0139626 | 0.408676 | 0.0294482 | 0.0484958 | 1.19557 |
| dev1 late_quench | 0.0127086 | 0.362928 | 0.0183412 | 0.0520511 | 1.07985 |
| dev1 split_panel | 0.0142525 | 0.345844 | 0.0235301 | 0.0594276 | 1.05073 |
| dev1 sparse_meter | 0.0146009 | 0.409822 | 0.0350987 | 0.0895382 | 1.22471 |
| fresh1 switchback | 0.0104069 | 0.317578 | 0.0103873 | 0.0106355 | 0.952431 |
| fresh1 trapped_dye | 0.0161303 | 0.357995 | 0.0149474 | 0.0483277 | 1.04953 |
| fresh1 fast_draw | 0.0127686 | 0.381058 | 0.0263946 | 0.111446 | 1.13461 |
| fresh1 late_quench | 0.0149427 | 0.403893 | 0.0181728 | 0.026734 | 1.16526 |
| fresh1 split_panel | 0.0133218 | 0.335726 | 0.0227779 | 0.0481545 | 1.0227 |
| fresh1 sparse_meter | 0.0198599 | 0.479859 | 0.0407446 | 0.108647 | 1.33644 |

## Self-adversarial controls

The five numerical columns below give pooled ratios. A failed hard requirement can preclude scoring.

| Control | Reward | Failed scored regimes | Expression | Phase | Activity | Capture | State |
|---|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 6/6 | 1.78092 | 1.41523 | 7.13756 | 3.65059 | 1.64025 |
| strong_competent_baseline | 0.0 | 6/6 | 1.20226 | 1.11575 | 2.06695 | 2.30295 | 1.14476 |
| decoupled_or_static | 0.0 | 6/6 | 8.80177 | 3.54375 | 9.20032 | 10.0209 | 2.58999 |
| standalone_bypass | 0.0 | 6/6 | — | — | — | — | — |
| nop | 0.0 | worker stopped | — | — | — | — | — |
| independent_routing | 0.0 | 3/6 | 1.09487 | 1.05288 | 1.50278 | 1.44669 | 1.05543 |

* The archived winner completes execution and passes the protected-source, atlas and resource checks. Every scored plate fails and all five pooled scores independently fail. Its first plate has a 7.08944 unit meter discrepancy.
* The strong baseline uses the calibrated atlas, joint kinetic smoothing, normalized uptake, the full irreversible ledger, exact metering and global assignment. It averages the previous mode and residue in each pulse likelihood using predictive priors. It satisfies conservation but fails the activity and capture ceilings in all six regimes.
* The static control uses calibrated profiles and independent kinetic and mode predictions. The bypass interpolates expression directly and then runs full coupled inference. It fails the required call traces and atlas tolerance. The untouched starter fails on an unimplemented method.
* The supplemental independent-routing ablation preserves the full within-well dynamics but normalizes assignments one row at a time. It includes individual Poisson factorials because a reader trace can now be reused. An earlier exploratory run omitted those factors. Its log, pilot-uncorrected.log, is excluded from all reported comparisons.

The release surface is limited to the nine files in PUBLIC-HANDOFF.md. The audit checks all task paths and bytes, including decompressed weight members. Prior role reports in this directory refer to Round 0. Role B should use the current blind manifest and public task only.
