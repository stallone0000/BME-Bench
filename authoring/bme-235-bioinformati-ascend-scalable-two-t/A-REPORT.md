# Role A engineering report, Round 1

## Scope and grounding

See PROVENANCE.md for the upstream map, architecture.md for the integration and the public contract for the measurement equations. I read the complete prior B review before editing. The round-zero task is unchanged in easy-pool. The earlier A report, status and handoff are preserved in r0/. Existing B and C reports refer to Round 0. The verified local upstream HEAD is 9bc7504d5c623857d53f11f94989481fda428377. No model downloads, external data, GPU or network service are needed.

The instantaneous tier and background layer retain the signed two-tier model. The paired initial states and feedback schedule extend the simulator. Four regimes have 1,000 independent systems apiece. R1 has shared upstream inputs and mixed degrees, R2 has a wide correlated upstream layer and cascades, R3 has opposing paths, correlated history and unequal cohorts, and R4 has converging hubs with reciprocal delayed feedback. Column order is permuted separately in each system. Twelve additional boundary systems exercise the public ranges, empty layers, strong correlations, offsets and deep paths. They are graded only on invariants. There is one public smoke input.

## Evidence for coupling

On 32 additional systems, a-controls/audit_r1.R checked the upstream function bodies for topological order, scalar CI and ancestry. It compared 4,221 scalar and batched CI probabilities (maximum difference 2.78e−15), checked the blanket results and replayed the eligibility masks. The guard retained 455 and rejected 37 candidates. The engine rejected an invalid second off-diagonal delayed input. An independent forward substitution in topological order matched all three response horizons starting at every condition within 1.67e−16. See r1/audit.log.

The reference builds a local C++17 extension. It centers the matched blocks per condition, forms Gram matrices and accounts for the target gain in all predictor cross-products. For each possible instantaneous parent set it fits the persistence term, searches optional lag and Z variables by triangular projection, and alternates selection with profiled innovation weighting. A subset recurrence optimizes the instantaneous order for those approximate local scores. The second stage searches only the engine's allowed instantaneous edges, considers the entire upstream layer and refits the chosen structural equations. This is a finite-sample heuristic. It assumes neither unique identifiability nor infinite-horizon stability.

## Controls and replay

The winning trial is identified in HARBOR-SOL62M-R0.json. r1/recover.sh reconstructs the final three files in a-controls/r0_winner/ from the trajectory's writing steps 8, 14, 23 and 41. Steps 18 and 21 made and then restored a temporary variant. Other experiments used scratch files. The preserved solver was compiled by its own order.R. On the archived Docker task it scored 72/72. All 65 graded values and the two invariant cases match the saved Harbor result exactly. See r1/replay.json and r1/winner.sha256. For Round 1 it receives the same R function signatures and its matrix output means zero delayed feedback. Its result can therefore be tested on both the old and the new scientific targets.

The strong control uses the same gain-aware joint candidate search, exact subset order optimizer, profiled condition variances, guarded refinement and iterative weighted final coefficient refit. It uses pooled slopes during support selection. The static control orders by upstream explained fraction and fits selected eligible residual predictors. The standalone control runs an RDS estimator and checks it produced a matrix, leaving the hooks unchanged. The no-op uses the starter. Each is run from a fresh image instance.

## Calibration history

An exploratory pilot of 600 systems per regime used stronger instantaneous links and provisional limits. The final generator uses 1,000 per regime with instantaneous magnitudes from 0.18 to 0.60, allowing weaker direct links to compete with delayed effects. The development and calibration streams were 75321641 and 18400211. Initial losses are in pilot2.json and calibrate.json. The early pilot limits were placeholders and are excluded from the final evidence.

The first independent stream, 438701273, passed all checks on the initial limits but left 13.76%, 13.43% and 13.73% margins on R3 ancestry, indirect ancestry and cross-lag error. It became calibration evidence. See r1/trial/. The final R3 ceilings on those metrics rose from 0.140, 0.179 and 0.369 to 0.143, 0.183 and 0.377. The pooled cross-lag limit rose from 0.285 to 0.289, while the R2 ancestry limits fell from 0.124 and 0.189 to 0.123 and 0.188. No simulator, oracle, mask or loss formula changed in this recalibration.

The task hashes were frozen before running fresh validation seed 938724451. Only the seed is changed by the validation mount. Every final result below is a new end-to-end run. The observed margins apply to these finite suites. They do not guarantee identical margins for every independent simulator or future seed.

## Frozen accuracy checks

Margins equal 100 × (1 − loss / ceiling). All 25 checks use full precision. Rounding here is for display only.

| Scope | Loss | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | ancestry f1 loss | 0.1135 | 0.090580 | 20.19% | 0.092283 | 18.69% |
| pooled | indirect f1 loss | 0.177 | 0.141687 | 19.95% | 0.143102 | 19.15% |
| pooled | direct coef error | 0.376 | 0.308878 | 17.85% | 0.313097 | 16.73% |
| pooled | cross lag error | 0.289 | 0.237991 | 17.65% | 0.237065 | 17.97% |
| pooled | propagation error | 0.364 | 0.299323 | 17.77% | 0.297665 | 18.22% |
| R1 | ancestry f1 loss | 0.114 | 0.091195 | 20.00% | 0.087836 | 22.95% |
| R1 | indirect f1 loss | 0.188 | 0.150689 | 19.85% | 0.143126 | 23.87% |
| R1 | direct coef error | 0.387 | 0.311904 | 19.40% | 0.307224 | 20.61% |
| R1 | cross lag error | 0.257 | 0.210122 | 18.24% | 0.202391 | 21.25% |
| R1 | propagation error | 0.338 | 0.270757 | 19.89% | 0.269197 | 20.36% |
| R2 | ancestry f1 loss | 0.123 | 0.095457 | 22.39% | 0.094469 | 23.20% |
| R2 | indirect f1 loss | 0.188 | 0.145124 | 22.81% | 0.144168 | 23.32% |
| R2 | direct coef error | 0.38 | 0.298508 | 21.45% | 0.304612 | 19.84% |
| R2 | cross lag error | 0.25 | 0.201113 | 19.55% | 0.201379 | 19.45% |
| R2 | propagation error | 0.334 | 0.264666 | 20.76% | 0.267671 | 19.86% |
| R3 | ancestry f1 loss | 0.143 | 0.109830 | 23.20% | 0.117145 | 18.08% |
| R3 | indirect f1 loss | 0.183 | 0.140497 | 23.23% | 0.148922 | 18.62% |
| R3 | direct coef error | 0.367 | 0.291692 | 20.52% | 0.301940 | 17.73% |
| R3 | cross lag error | 0.377 | 0.306709 | 18.64% | 0.303930 | 19.38% |
| R3 | propagation error | 0.461 | 0.375858 | 18.47% | 0.360626 | 21.77% |
| R4 | ancestry f1 loss | 0.082 | 0.064766 | 21.02% | 0.066481 | 18.93% |
| R4 | indirect f1 loss | 0.166 | 0.133473 | 19.59% | 0.133191 | 19.76% |
| R4 | direct coef error | 0.404 | 0.325183 | 19.51% | 0.330187 | 18.27% |
| R4 | cross lag error | 0.275 | 0.221539 | 19.44% | 0.226932 | 17.48% |
| R4 | propagation error | 0.358 | 0.286010 | 20.11% | 0.293166 | 18.11% |

## Docker evidence

Each fresh container passed all 12 boundary checks and 4,000 scored interface checks. The two repetitions of each reference suite have identical full-precision scores. Time covers generation, worker startup and execution, independent regeneration, eligibility replay, and grading. Peak container memory includes installation and smoke.

| Run | Reward | Checks passed | Worker s | Worker peak MiB | Total s | 600 s / total | Container peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 32/32 | 33.754 | 405.96 | 72.172 | 8.31× | 1763.7 |
| dev2 | 1.0 | 32/32 | 49.059 | 405.86 | 100.153 | 5.99× | 1763.7 |
| unseen1 | 1.0 | 32/32 | 34.592 | 407.14 | 72.589 | 8.27× | 1767.3 |
| unseen2 | 1.0 | 32/32 | 48.531 | 406.98 | 101.591 | 5.91× | 1766.6 |
| r0_winner | 0.0 | 7/32 | 58.542 | 393.39 | 105.097 | 5.71× | 1744.9 |
| strong_competent_baseline | 0.0 | 25/32 | 32.048 | 406.03 | 85.616 | 7.01× | 1763.7 |
| decoupled_or_static | 0.0 | 7/32 | 38.551 | 401.57 | 95.95 | 6.25× | 1745.0 |
| standalone_bypass | 0.0 | 7/32 | 34.614 | 398.37 | 101.883 | 5.89× | 1762.8 |
| nop | 0.0 | 7/32 | 44.169 | 398.11 | 107.106 | 5.60× | 1762.8 |

| Control | Ancestry | Indirect | Direct | Cross-lag | Propagation | Failed regimes |
|---|---:|---:|---:|---:|---:|---|
| r0_winner | 0.42072 | 0.55542 | 0.76478 | 1.00000 | 1.00000 | R1, R2, R3, R4 |
| strong_competent_baseline | 0.10239 | 0.15743 | 0.32158 | 0.32716 | 0.36843 | R1, R2, R3, R4 |
| decoupled_or_static | 0.67052 | 0.83068 | 0.99642 | 1.00000 | 1.00000 | R1, R2, R3, R4 |
| standalone_bypass | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | R1, R2, R3, R4 |
| nop | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | R1, R2, R3, R4 |

The previous winner fails all 25 accuracy gates, including the instantaneous graph and coefficient checks alone. The strong baseline clears the pooled graph and direct checks but fails cross-lag recovery in every regime. All failures are quantitative. No control needed an exception, integrity failure or timeout.

## Reproduction

From the private authoring directory on the ARM64 host with the shared base image present, run the following. The config uses named, network-disabled, automatically removed containers with a cleanup trap, 4 GiB, two CPUs, and the four two-thread environment settings. Every build, including the archived replay, uses the same requested Round 1 tag. Docker evidence is under r1/. The run harness stores each complete result JSON and the verifier log including the reward. The validation overlay changes the seed alone.

```bash
set -eu
. ./config
old="$a/../../easy-pool/${id}__round-0"
docker build -t "$tag" "$old/environment"
run_task -v "$old/tests:/tests:ro" "$tag" bash -ec 'bash /controls/r0_winner/run.sh; bash /tests/test.sh >&2; cat /logs/verifier/results.json' > r1/replay.json
build_task
run_task -v "$t/tests:/tests:ro" -v "$(realpath "$a/upstream-repo/R/ascend.R"):/reference.R:ro" "$tag" Rscript --vanilla /controls/audit_r1.R > r1/audit.log
./full.sh dev1 dev2 unseen1 unseen2
./full.sh r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
python3 report.py
docker rmi -f "$tag" || true
```

The handoff scan includes all task text, filenames and symlink checks. PUBLIC-HANDOFF.md contains the public hashes. The full delivery hashes are in r1/frozen.sha256. The public license remains byte-identical to the archive. Harbor 0.28.0 loaded the frozen task (r1/loader.log). Execution used Docker directly with networking disabled. The task metadata retains the default Harbor network mode and offline operation is a contractual requirement. A new independent Role B review and a new solver trial have yet to run.
