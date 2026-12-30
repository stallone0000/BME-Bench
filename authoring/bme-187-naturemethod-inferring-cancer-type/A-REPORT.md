# Round 2 Role A engineering report

The oracle passed 38 of 38 checks in each of four Docker runs. All six negative controls received zero. The twelve binding quality limits had 15.22% to 21.33% headroom over the development and fresh validation suites. The minimum runtime factor was 15.00×. This is local Role A verification. A new blind Role B evaluation and a model trial remain outstanding.

## What changes the inference problem

Round 1 made every outcome likelihood constant within a seeding signature. Exact signature masses then fixed the assay normalizers. Round 2 adds a separate site-of-origin panel measured on the same histories. Its indicators are chosen by discrimination within groups of histories agreeing on all earlier indicators. Preserving each panel leaves their association undetermined. A seeding group can now have several different likelihoods. Submitted and reference distributions have separate normalizers.

The archive is irrevocably frozen before the first result. The read order switches across panels. Depletion depends on both the true bit and measured result. Repeated readout can irreversibly degrade quality. The five reconstruction measurements use all 63 prefixes. The forecast tests the 28 branches where both panels have already been sampled and a future result remains. A pilot including second-result forecasts also rewarded a two-readout optimizer. The final experiment isolates forecasts of tests three through five. The exact same truncated optimizer now fails. See results/early for superseded pilot receipts. The final validation bank was drawn after that revision.

The shared limit of 12P rows and the individual cap of 20 apply to actual eligible labelings. No relaxation to synthetic fractional histories is allowed. The 8 and 4 marginal totals impose at most 11 independent equalities even though there can be 32 joint states. Feasibility follows from the reference distribution itself. A cycle of supported cells can transfer mass with alternating signs until a cell disappears while preserving both marginals. With only a forest left, at most eleven cells are needed. Choosing a single eligible labeling per cell is then feasible. Good conditional approximation under the remaining capacity is the hard part.

The task retains the pinned upstream tensor tree expansion, witness threshold, site adjacency, recurrence definition, genetic and organ priors, Pareto filter and joint cohort calibration. The driver and both supplied prefixes are unchanged. See PROVENANCE.md for source mapping and UPSTREAM-LICENSE for attribution. The assays and limits are synthetic research extensions. There are no clinical records or network dependencies.

## Recovered winner

recover.py replays the source-writing portions of the archived trajectory, including the final portfolio change. The four source files and installer are in a-controls/r1_winner. results/r1.sha256 records their checksums. Against the archived verifier this build earned 1.0 on all 37 checks and reproduced the reported regime risks. The same sources and compiler flags earned 0.0 against Round 2. Peak signature error was 0.360632 against 0.00001. The original seeding table alone agreed within 1.92e-8. The winning archive fails even if its original weights could be replaced freely.

support.py examines every nonempty subset of origin columns for each reported support. Its required probability minus a tolerance per column cannot exceed the sum of available neighboring seed row masses plus one tolerance per such row. Violations certify infeasibility for 568 of 720 patients, distributed 97, 95, 102, 95, 92 and 87 across the regimes. The largest shortfall after tolerances was 0.51787. This diagnostic uses only the unchanged calibrated target, marker definitions and submitted support. See results/support.log. The signature constraints are part of the scientific specification and apply to every implementation.

## Implementation and audit

The solution compiles a conditional subtree search with ancestral route masks. It uses the supplied batch Pareto filter on score triples, retaining labeling multiplicities for calibration. Archive construction uses a stratified candidate set and alternating transfers around cycles. The search uses a quadratic approximation to conditional errors, including a log-odds derivative, then scores alternatives with their exact individual normalizers. A cohort budget optimization selects among patient alternatives. The discrete compression is heuristic and has no optimality guarantee.

The private verifier reuses the archived independent enumeration and separate simplex fit. The new measurement code computes both distributions directly. It uses breadth-first outcomes and forward propagation of quality masses. The oracle traverses the binary tree recursively. audit.py checked 37,455 assignments on 96 small trees, including 10,732 repeat-bearing histories and 211 eligible labelings. It checked marker choices by direct pair comparisons, all 2,016 prefix likelihoods by summing over full outcomes and timing of first degradation, and all six errors on 30 additional comparisons. All checks passed. Two inherited fixtures had incomplete or rounded row sums. Only their normal tissue fractions changed. The audit verified complete witness coverage and normalized rows in both banks, interface cohorts and temporal fixtures.

## Frozen limits

The following figures use unrounded grader values. Headroom is 100 times one minus value divided by limit. Accuracy tolerances, exact conservation, capacity bounds and resource checks are separate from the twelve continuous quality gates.

| Measurement | Maximum | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| Origin | 0.218 | 0.174433 | 19.98% | 0.176748 | 18.92% |
| Seeder | 0.146 | 0.116918 | 19.92% | 0.118781 | 18.64% |
| Route | 0.265 | 0.211803 | 20.07% | 0.217021 | 18.11% |
| Carrier | 0.178 | 0.142493 | 19.95% | 0.144675 | 18.72% |
| Panel linkage | 0.485 | 0.389345 | 19.72% | 0.391728 | 19.23% |
| Forecast | 0.532 | 0.428568 | 19.44% | 0.428631 | 19.43% |

| Regime risk | Maximum | Dev | Margin | Fresh | Margin | Strong baseline |
|---|---:|---:|---:|---:|---:|---:|
| Organ preference | 1 | 0.800380 | 19.96% | 0.847835 | 15.22% | 1.104331 |
| Ancestral return | 1 | 0.801776 | 19.82% | 0.813479 | 18.65% | 1.085756 |
| Multifurcation | 1 | 0.793690 | 20.63% | 0.790479 | 20.95% | 1.129090 |
| Parallel spread | 1 | 0.801462 | 19.85% | 0.797054 | 20.29% | 1.092645 |
| Scale and observation threshold | 1 | 0.800123 | 19.99% | 0.828023 | 17.20% | 1.104051 |
| Calibration contrast | 1 | 0.801015 | 19.90% | 0.786736 | 21.33% | 1.140805 |

## Control matrix

| Docker run | Reward | Passed | Failed regimes | Forecast error | Main wall s | Repeat wall s | Full s |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev-A | 1.0 | 38/38 | 0 | 0.428568 | 29.65 | 2.12 | 39 |
| dev-B | 1.0 | 38/38 | 0 | 0.428568 | 29.95 | 1.96 | 38 |
| validation-A | 1.0 | 38/38 | 0 | 0.428631 | 30.94 | 2.28 | 40 |
| validation-B | 1.0 | 38/38 | 0 | 0.428631 | 28.42 | 1.86 | 37 |
| r1_winner | 0.0 | 35/38 | 0 | 0.573789 | 30.41 | 2.32 | 39 |
| strong_competent_baseline | 0.0 | 31/38 | 6 | 0.682716 | 22.91 | 1.71 | 32 |
| two_stage | 0.0 | 37/38 | 0 | 0.582960 | 29.10 | 2.72 | 38 |
| decoupled_or_static | 0.0 | 30/38 | 6 | 0.600242 | 27.46 | 2.01 | 35 |
| standalone_bypass | 0.0 | 37/38 | 0 | 0.428568 | 32.18 | 2.46 | 42 |
| nop | 0.0 | 1/14 | — | — | — | — | 3 |

The original winner also exceeded the pooled forecast ceiling. The strong control solves the exact population and calibration, fits a feasible coupling by minimum-cost linear programming using joint probability and within-cell distortion, then optimizes representatives, splits and cohort allocation under full serial likelihoods. Fixing the coupling at that vertex missed the forecast ceiling and all six regime limits. The two-stage control uses the same compression architecture through the first two readouts. The static control optimizes only the initial distribution. The standalone alternative replaces the immutable driver with a separate certificate calculation and otherwise passes. The untouched starter stops at its unimplemented function. No control branches on hidden inputs.

## Evidence and reproduction

Development uses seed 394051. Final validation uses 81957204. Each bank contains 720 scored patients across 30 cohorts. A common set of boundary and recurrence probes is excluded from quality averages. The private sampler selects for complete witness coverage, multiple parsimony triples, 350–2900 eligible histories and ancestral recurrence in the return regime. The published interface bound remains 12,000. Sampling uses the input and exact population only. Seed 7021259 belonged to the superseded pilot. Frozen hashes are in results/task.sha256 and results/banks.sha256. The anonymity scan reads all 20 task files, including the decompressed hidden bank. PUBLIC-HANDOFF.md contains only public information.

The maximum oracle main wall time was 30.938 s out of 480 s. Maximum repeat wall time was 2.282 s out of 60 s. Maximum verifier time was 38.587 s out of 600 s. The full column includes installation and container overhead. Maximum RSS was 590.79 MiB. The largest archive with certificates used 1,031,268 bytes. Maximum theta, signature and score errors were 4.18e-07, 3.48e-07 and 1.78e-15. Every new-process comparison had zero difference. Both complete reruns agreed byte for byte on the serialized scored outputs, with the following SHA-256 digests.

* Development `4c099a844c026c1541f70d87dc8ac8392e27d8a0c5baaba5210561d69bb504c9`
* Validation `60f53140fc29a544eccf078ee8659197516f02ee62a8decb5bbc378fd273c423`

From this directory run the following commands on the target host. Each manual Docker invocation uses automatic removal, two cores, four thread limits of two, a 4 GiB cgroup limit, no network and an exit cleanup trap. The grader sets one numerical library thread per worker. The two CPU cores are available for helper code. The private run uses the task's own solve and test entry points. The benchmark remains a single CPU task on the ARM64 compbio-gpu image.

```bash
./run.sh build
./run.sh replay replay
./run.sh audit audit
./run.sh support support
for group in dev validation archive truncated other; do ./matrix.sh "$group"; done
python3 check.py
docker rmi -f bmebench-a-bme-187-naturemethod-inferring-cancer-type:r2 || true
```

The results directory contains individual logs and JSON receipts plus matrix.json. The round1 directory retains the previous authoring files. Historical reviewer reports predate this task revision. Keep all controls, seeds, receipts, source attribution and the reference implementation private during blind review.
