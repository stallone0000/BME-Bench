# Role A · Round 2 · Causal transfer with delayed chamber measurements

## Task and lineage

Read the complete prior B report before editing. The previous task and its independent B verifier were preserved in easy-pool. The new task extends the verifier in the active task directory. The previous A files and controls are saved in the private r1 directory. This is a single CPU inverse problem in T05_CSB on the compbio-gpu ARM64 stack. Harbor 0.28.0 parsed task.toml. No model, dataset or package download was needed.

The upstream checkout at 17dd9c17d0f18dd613f96549fdaee8b8fcd07a9b supplies the single-gene 64–16–1 ReLU model, first-layer EWC term, normalized TF–RE motif graph, cosine binding and absolute edge reduction. PROVENANCE.md maps each to its source. Both frozen prefixes remain byte-identical. The binding readout now enters a later exposure probability. All five readouts depend on the same committed first-layer adjustment. The synthetic observation, exposure and transport laws are benchmark assumptions. They carry no experimental or clinical validation claim.

## What changed

* On returning, a context can switch programs via a signed within-class reassignment. The transition depends on binding before exposure and the immediately preceding exposure across contexts. An exposure changes both the program and the two residence fractions. A matching current program does not imply matching retained material.
* Both stages retain mass over original cohorts. The outlet record is immediate. The upstream record for that triplet arrives two acquisitions later, without resetting at release boundaries. Their trivariate residuals have calibrated cross-correlation, a common damage event and offsets from the original registration and polarity. The last two readings are incomplete at every commitment.
* Six releases per target, 1,280 targets per regime, four regimes and 30,720 signed allocation audits per pass. The evaluator supplies a private copy of the current packet only, validates immutable inputs, copies the output and scores it before the next call. Additional tests cover fresh, interleaved and truncated streams, unused fields, zero transitions, d=11 with k=4, independent edge extraction and mass-budget feasibility. The public smoke test checks one release for shapes and finiteness.
* Regime 1 emphasizes persistent registration, long residence and burst damage. Regime 2 combines frequent switching, dropout, informative pairing and strong motif regularity. Regime 3 uses weak pairing, high sign persistence and anisotropic errors. Regime 4 broadens panel sizes and active nonlinear rows. Regime identity is withheld. The contract gives the laws, budgets and every ceiling.

## Inference and independent checks

The reference keeps a bounded distribution over program histories and both chamber populations. It propagates 12 registration and polarity probabilities per history. For incomplete triplets it commits from outlet evidence while retaining the distribution before those two records. When the upstream channel arrives it closes those records using the paired likelihood with the original covariances, damage and offsets. The source output is a marginal mean. Candidate truncation makes the deployed solution approximate.

The private independent_check.py enumerates program paths, recomputes each prefix from scratch with scalar upstream network calls and evaluates a dense joint covariance. With trimming disabled the largest coordinate difference over 24 prefixes was 5.83e−14 (r2/dense-final/console). The evaluator computes scientific readouts independently with NumPy. It compares signed attributions with direct subset differences.

## Controls and calibration

Replayed the winning edits from the archived trajectory, including both edit blocks in step 11. The incomplete first recovery in r2/unoptimized was discarded after its losses differed. The recovered submission in a-controls/r1_winner reproduces all 25 original reported losses on the archived verifier. The very same files run unadapted against Round 2. See the replay script and hashes alongside them.

The strong control retains joint history, switching, the two-triplet delay, marginal covariance, shared damage and exact network edges. It assumes zero channel correlation conditional on damage. The static control allows exposure-dependent residence but keeps each original program. The greedy control commits to one history after receiving late evidence, retaining full registration uncertainty. The separate predictor passes its own smoke run but leaves the two submitted modules untouched. The nop control uses the original stubs.

The initial unbounded normalized error passed the task on new streams but gave margins from 9.66% to 26.38%. That panel was reclassified as development. The final score bounds each normalized squared error contribution by including the error in its own denominator. The zero-transfer reference uses the identical transformation, so every frozen-atlas ratio is one. This reduces the effect of individual outlying panels. All scopes use the same transformation. Three calibration panels gave the values in r2/calibration.log. Per-regime ceilings use the mean development loss divided by 0.805, rounded to three decimals. The pooled divisor is 0.824. The limits were fixed before generating the final fresh seeds. Each pooled ceiling is stricter than the mean of its four regime ceilings. Prior pilot and calibration runs are excluded from the final evidence.

## Docker evidence

| Run | Reward | Passed | Seconds | Peak MiB | Failed ceilings by regime, then pooled |
|---|---:|---:|---:|---:|---|
| archived | 1.0 | 44/44 | 152.97 | 560.99 | 0 / 0 / 0 / 0 / 0 |
| r1_winner | 0.0 | 20/45 | 272.87 | 563.80 | 5 / 5 / 5 / 5 / 5 |
| strong_competent_baseline | 0.0 | 20/45 | 116.34 | 573.85 | 5 / 5 / 5 / 5 / 5 |
| decoupled_or_static | 0.0 | 20/45 | 89.83 | 573.86 | 5 / 5 / 5 / 5 / 5 |
| greedy | 0.0 | 20/45 | 66.06 | 574.34 | 5 / 5 / 5 / 5 / 5 |
| standalone_bypass | 0.0 | 6/45 | 0.04 | 502.84 | entry points absent |
| nop | 0.0 | 6/45 | 0.04 | 502.82 | entry points absent |
| dev-1 | 1.0 | 45/45 | 85.89 | 574.30 | 0 / 0 / 0 / 0 / 0 |
| dev-2 | 1.0 | 45/45 | 94.60 | 574.30 | 0 / 0 / 0 / 0 / 0 |
| validation-1 | 1.0 | 45/45 | 112.20 | 574.26 | 0 / 0 / 0 / 0 / 0 |
| validation-2 | 1.0 | 45/45 | 110.88 | 574.42 | 0 / 0 / 0 / 0 / 0 |

## Frozen loss table

| Scope and readout | Limit | Dev | Dev margin | Fresh | Fresh margin | R1 winner | Strong control |
|---|---:|---:|---:|---:|---:|---:|---:|
| regime_1_transfer | 0.516 | 0.408336 | 20.87% | 0.417787 | 19.03% | 0.953140 | 0.638093 |
| regime_1_binding | 0.547 | 0.434074 | 20.64% | 0.447625 | 18.17% | 0.970110 | 0.679158 |
| regime_1_tf | 0.482 | 0.381976 | 20.75% | 0.397544 | 17.52% | 0.922901 | 0.627854 |
| regime_1_re | 0.500 | 0.395006 | 21.00% | 0.403215 | 19.36% | 0.927627 | 0.632067 |
| regime_1_expression | 0.500 | 0.394497 | 21.10% | 0.408487 | 18.30% | 0.901275 | 0.624036 |
| regime_2_transfer | 0.512 | 0.414057 | 19.13% | 0.417958 | 18.37% | 0.943274 | 0.591901 |
| regime_2_binding | 0.538 | 0.438144 | 18.56% | 0.431781 | 19.74% | 0.944519 | 0.622764 |
| regime_2_tf | 0.461 | 0.378662 | 17.86% | 0.377542 | 18.10% | 0.901416 | 0.568547 |
| regime_2_re | 0.505 | 0.413157 | 18.19% | 0.407129 | 19.38% | 0.920537 | 0.601514 |
| regime_2_expression | 0.498 | 0.406606 | 18.35% | 0.406375 | 18.40% | 0.881191 | 0.583500 |
| regime_3_transfer | 0.382 | 0.318795 | 16.55% | 0.304682 | 20.24% | 0.944968 | 0.510788 |
| regime_3_binding | 0.411 | 0.342852 | 16.58% | 0.323476 | 21.30% | 0.949670 | 0.547225 |
| regime_3_tf | 0.359 | 0.298426 | 16.87% | 0.287296 | 19.97% | 0.896339 | 0.496356 |
| regime_3_re | 0.353 | 0.294171 | 16.67% | 0.286783 | 18.76% | 0.908148 | 0.498833 |
| regime_3_expression | 0.366 | 0.304343 | 16.85% | 0.294265 | 19.60% | 0.875747 | 0.498613 |
| regime_4_transfer | 0.390 | 0.308903 | 20.79% | 0.315170 | 19.19% | 0.948871 | 0.521794 |
| regime_4_binding | 0.418 | 0.331816 | 20.62% | 0.336286 | 19.55% | 0.941213 | 0.556146 |
| regime_4_tf | 0.378 | 0.297532 | 21.29% | 0.303047 | 19.83% | 0.903857 | 0.519547 |
| regime_4_re | 0.389 | 0.310363 | 20.22% | 0.311223 | 19.99% | 0.905890 | 0.524980 |
| regime_4_expression | 0.393 | 0.308322 | 21.55% | 0.316756 | 19.40% | 0.886940 | 0.521871 |
| pooled_transfer | 0.440 | 0.362523 | 17.61% | 0.363899 | 17.30% | 0.947563 | 0.565644 |
| pooled_binding | 0.468 | 0.386722 | 17.37% | 0.384792 | 17.78% | 0.951378 | 0.601323 |
| pooled_tf | 0.410 | 0.339149 | 17.28% | 0.341357 | 16.74% | 0.906128 | 0.553076 |
| pooled_re | 0.427 | 0.353174 | 17.29% | 0.352088 | 17.54% | 0.915550 | 0.564348 |
| pooled_expression | 0.429 | 0.353442 | 17.61% | 0.356471 | 16.91% | 0.886288 | 0.557005 |

Both independent executions on each panel matched on all 25 numeric losses. Headroom is 100 × (1 − loss / ceiling). Across both panels it ranged from 16.546% to 21.546%. The slowest oracle used 112.20 seconds, leaving a factor of 5.17 against the worker limit and 5.35 against the outer timeout. RSS and runtime are hard resource caps. The headroom band applies to the five scientific losses at each scope.

Development seeds were [7232101, 7232202, 7232303, 7232404]. The validation seeds were [235435621, 915612382, 173032187, 4145001851]. These measures cover the specified streams only. No solver success rate is inferred from the controls.

## Reproduction

From the repository root, build the environment with tag `bmebench-a-bme-232-naturebiotec-inferring-gene-regula:r2`. The private runner `r2/evaluate` accepts the run names in the table except archived. For archived use `run` with command `bash /controls/r1_winner/install && bash /tests/test.sh` and the absolute archived tests directory as its third argument. All manual runs use automatic removal, a unique container name, two CPUs, all four requested thread environment settings, a 4 GiB memory limit and disabled networking. The verifier uses one Torch thread. The build uses the local ARM64 compbio image. The private `r2/validate.py` checks task and control hashes, archived replay, published thresholds, holdout-only seed differences, deterministic losses, resource headroom, and control failures. Raw evidence is in `r2/<run>/`. The final manual tag was removed after verification.
