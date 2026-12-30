# Role A verification, Round 1

This remains one static method in the adapted attention implementation. The source mapping and licenses are in PROVENANCE.md. I read the previous B report in full before editing. Its checks and the previous C report cover Round 0 only.

## Changed deployment

Each scan uses a single synthetic locus and frozen two-block encoder for four successive masked batches. The banked device has 30 addresses out of 80–125, with one shared support for 24 block/view/head combinations. Each masked view needs paths through two different banks. Each transition allows four admissions, with nine across the scan. A dropped address cannot return. Even when support is stable, a retained row at block two must reuse the last committed block-one output for that view until its own token changes. The verifier remaps by token position and refreshes only the affected views. Class and intact rows can remain stale for the whole scan. Log weights can change but cannot replace committed values. The second block's queries, residuals and nonlinear path use the current first block. This is a simulated hardware policy for repeated numerical inference. There is no checkpoint, label target or biological performance claim.

The driver keeps future requests outside the persistent compiler process. It sends the current request and cloned committed state, then checks numeric outputs and computes the next state from its own model copy. The compiler runs on a verified copy of the three source modules with one PyTorch thread. Tests check source integrity, tensor schema, model and history preservation, deterministic repeats after intervening requests, peak resident size and workspace integrity. Process separation limits accidental access to future data. The contract also rules out access to system resources outside this interface. File access and evaluator introspection are forbidden by contract.

All 60 scalar moment residuals are per-epoch conservation invariants. Final channel means for intact and masked groups and feature mass per head and block must agree within 1e-6 everywhere. The 18-channel normalization introduces two redundant equations. This replaces averaging away violations between samples and heads. There are six separate fidelity scores with pooled and maximum-regime limits. Cache directly measures committed inputs, Drift measures errors in successive unmasked changes, and Readout retains the previous equal-weight vocabulary and response definition.

## Evidence and reconstruction

All paths below are under r1/ unless indicated. The previous winner is in ../a-controls/r0_winner/. Its recover.py reapplies the edits in trajectory steps 11, 16, 22 and 30, checks the 14,810-byte intermediate and the lines displayed at step 34, then applies the last patch at step 43. The entire resulting layers.py is installed unchanged for both rounds. The archived task copy and original job remain untouched. The reconstructed file passed 94/94 checks on the archived verifier. The complete metrics dictionary in old/results.json equals the original solver job's recorded dictionary.

The 24 scans cross six masking regimes with paired locus families. Random shifts use isochores and long fragmented loci, shared hotspots use GC-rich and shared-mask loci, disjoint partitions use homopolymer and dispersed-mask loci, moving windows use repeats and edge annotations, alternating halves use fragmentation and asymmetric intervals, and boundary enrichment uses touching and chimeric loci. Each regime has four independent scans. The suites resample DNA, masks and interval locations against a fixed fleet of 24 frozen numerical encoders. Encoder weights differ across scans. Each stratum uses the same numerical encoder across suites. The alternate test directories differ from the task tests only by the generator offset. No evaluation seed, future request, hidden label or reference support enters the solution.

I rejected a preliminary variant with a further between-group occupancy contrast after its conservation failures. The final task keeps the headwise occupancy and grouped embedding invariants. An additional calibration failure after requiring distinct mask banks motivated deterministic support retries. The oracle builds stale-aware quadratic column fits, selects a bank-feasible initial support, ranks legal same-bank exchanges, fits shared offsets through both blocks and the full vocabulary quadratic form, and corrects conserved means using a rank-aware Jacobian solve. A failed fit can trigger a new legal support. It targets zero residual. No metric floor or deliberate degradation is used.

## Reproduction

Build from the environment directory using the requested Round 1 image tag. From r1/, run `./run.sh my_dev /solution/solve.sh` or add `validation` as the third argument. For a control replace the second argument with `/controls/NAME.sh`. Each invocation uses a fresh automatically removed two-CPU container with all four thread caps set to two, no network, and read-only test and installer mounts. The per-run directories include results.json, reward.txt and run.log. The dedicated probe in final_probe.log checks the smoke, 96 panel specifications, epoch-zero equivalence to the public sparse forward, retired addresses, shifted offsets, view-specific refresh and stale row propagation. The public handoff hashes are generated by r1/audit.py from the authoring directory in the Harbor environment.

### Scope of fresh-seed validation

In an exploratory run (exploratory/val_a, offset 31957800) I varied both the input distribution and the entire fleet of random encoders. The oracle passed all 69 checks with no conservation failures, but the worst Readout margin fell to 9.07%. For the final deployment test I fixed the 24 encoders and resampled the inputs using a new offset. This separates variation across successive requests from replacing the deployed model. The first paired resampling at offset 59469300 gave 24.99% worst Cache slack at the preliminary 0.138 limit. I tightened this limit to 0.1335, then used a fresh validation offset of 73840100 with the same solver and development scans. The paired.log audit verifies that the three final suites contain 72 distinct loci and 288 distinct mask triples. The 15–24% target applies to the benchmark's development and independent input resamplings. It does not guarantee equivalent margins for arbitrary replacement models.


## Final container matrix

| Run | Reward | Passed | Seconds | Peak MiB | Largest moment error |
|---|---:|---:|---:|---:|---:|
| dev_a | 1.0 | 69/69 | 114.007 | 1495.5 | 8.242e-10 |
| dev_b | 1.0 | 69/69 | 91.474 | 1494.8 | 8.242e-10 |
| calibration_final | 1.0 | 69/69 | 113.585 | 1496.5 | 9.272e-10 |
| val_a | 1.0 | 69/69 | 109.543 | 1495.3 | 8.13e-10 |
| val_b | 1.0 | 69/69 | 92.725 | 1493.7 | 8.13e-10 |
| r0_winner | 0.0 | 8/93 | 75.212 | 1409.9 | 0.08449 |
| strong_competent_baseline | 0.0 | 63/69 | 109.608 | 1410.9 | 0.0003499 |
| decoupled_or_static | 0.0 | 53/82 | 8.973 | 1399.9 | 0.1893 |
| fixed_oracle | 0.0 | 69/82 | 102.759 | 1490.1 | 9.071e-10 |
| standalone_bypass | 0.0 | 5/6 | 3.65 | early stop | — |
| nop | 0.0 | 5/6 | 4.246 | early stop | — |

Independent reruns have identical metrics and check outcomes on development and validation. Wall time and measured peak RSS varied. Slowest oracle wall time gives 4.91× against the internal worker budget and 5.26× against the external budget. Memory is a separate hard cap. Early returns skip later checks. Additional failures are logged per offending transition or mask row.

* r0_winner passed source and interface checks. It incurred 48 bank violations and 24 illegal transitions. It failed headwise conservation in 6 regimes even before the first transition.
* strong_competent_baseline uses the rolling stale-aware support and exchange policy with full two-block objectives, all six axes and all conservation targets. Its strong-Wolfe L-BFGS runs up to 315 iterations over four penalty stages reaching 1e8. All 96 epochs replayed. Peak conservation errors were 2.535e-05, 2.04e-05, 0.0003499, 9.187e-06, 0.0001386, 2.38e-05. It failed 6 of six regimes on conservation alone. It passed every fidelity limit.
* decoupled_or_static selects a legal initial support and refits the quadratic coefficients on that support each epoch. fixed_oracle also runs full nonlinear refinement and moment correction while keeping initial positions. The latter missed the two-bank mask rule 13 times despite passing the fidelity and conservation checks.
* standalone_bypass provides a separate library containing the rolling optimizer. Its external smoke passes, but the required method still raises NotImplementedError. nop leaves the workspace unchanged. Both fail at the compiler call.

## Fidelity margins

Each percentage is 100 × (1 − measured / limit), evaluated before rounding. Exact conservation, integer budgets, schema, repeatability and resource checks are hard invariants, separate from these continuous quality axes.

| Scope | Axis | Limit | Development | Calibration | Fresh validation |
|---|---|---:|---:|---:|---:|
| pooled | state | 0.139 | 0.1100115 (20.86%) | 0.1101377 (20.76%) | 0.1105872 (20.44%) |
| pooled | response | 0.0915 | 0.0726994 (20.55%) | 0.0718147 (21.51%) | 0.0727656 (20.47%) |
| pooled | occupancy | 0.0495 | 0.0392756 (20.66%) | 0.0398792 (19.44%) | 0.0393138 (20.58%) |
| pooled | readout | 0.094 | 0.0732989 (22.02%) | 0.0746024 (20.64%) | 0.0741661 (21.10%) |
| pooled | cache | 0.125 | 0.0992137 (20.63%) | 0.0981432 (21.49%) | 0.1005220 (19.58%) |
| pooled | drift | 0.139 | 0.1094615 (21.25%) | 0.1096336 (21.13%) | 0.1113005 (19.93%) |
| worst | state | 0.151 | 0.1218198 (19.32%) | 0.1216643 (19.43%) | 0.1249510 (17.25%) |
| worst | response | 0.1 | 0.0785694 (21.43%) | 0.0787469 (21.25%) | 0.0792717 (20.73%) |
| worst | occupancy | 0.054 | 0.0421998 (21.85%) | 0.0427801 (20.78%) | 0.0433107 (19.80%) |
| worst | readout | 0.107 | 0.0867877 (18.89%) | 0.0878875 (17.86%) | 0.0853631 (20.22%) |
| worst | cache | 0.1335 | 0.1083198 (18.86%) | 0.1065050 (20.22%) | 0.1123043 (15.88%) |
| worst | drift | 0.152 | 0.1200726 (21.00%) | 0.1229608 (19.10%) | 0.1269926 (16.45%) |

The checked task manifest is r1/manifest.sha256. The public-only hash list is in PUBLIC-HANDOFF.md. See the generator offsets and run details in A-STATUS.json.
