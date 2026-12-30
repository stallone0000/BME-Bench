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
