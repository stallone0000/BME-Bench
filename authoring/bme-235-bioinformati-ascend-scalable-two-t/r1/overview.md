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
