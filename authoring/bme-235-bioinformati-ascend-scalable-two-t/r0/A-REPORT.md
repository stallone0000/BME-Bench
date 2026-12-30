# Role A engineering report

## System and scope

The repository passed Stage 0. The paper's estimand is foreground ancestry and its rank and orientation failures motivate a signed-network extension. See PROVENANCE.md for the exact source map. No pretrained model, clinical data, translation of patient records, or external service participates. The simulator makes matched continuous upstream and expression assays in independent cohorts. Standardized correlated backgrounds enter a random signed acyclic transcript network. The network and cross-tier coefficients persist across cohorts while innovation variances and measurement offsets change. Cohort sizes differ. Order is permuted before simulating expression. There is no ordering signal in X indices.

The 12 rows in tests/panels.R vary sparsity, hub concentration, Z connectivity, number of observed anchors, degree of innovation heterogeneity, effect range, panel count and sample size. Each row generates 144 systems with at least one indirect path and at least d direct transcript edges. The largest systems have 14 transcript nodes, giving over 87 billion possible permutations. Errors in one direct estimate can affect many ordered pairs and transmitted responses. Aggressive fitting reduces misses but increases false reachability. A shortcut can improve reachability while hurting indirect F1 and signed effect recovery.

## Integration and numerical checks

The cleaned research library in engine.R runs the upstream graph routines and Fisher tests, the blanket grow/shrink loop with a batched grow test, and the guarded union on every system with proposed candidates. Its first sweep returns the Z pools. The editable order.R stage proposes a complete order. The engine treats earlier transcripts as provisional non-descendants, relearns the blankets, then admits only X candidates surviving the common non-descendant guard and pair test. The editable effects.R stage must fit within those constraints. The driver checks the fixed library digest, runs both stages for every panel group and transmits numeric orders and coefficients to an independent R grading process. That process recomputes the masks and evaluates strict closure using true_ancestral, converting its NA diagonal to excluded self-pairs. All simulator truths remain in the grading process. Serialized worker input contains panels only. The grader runs in the main container under the prescribed shared-container model. It does not provide adversarial isolation from root.

The private audit in a-controls/audit.R compared the upstream function bodies for topo_order, ci_pval and true_ancestral against the cleaned library. On 12 separate phantoms the maximum discrepancy across 2,534 scalar versus batched test probabilities was 2.11e−15. Refreshed blankets offered 371 candidate X edges, of which 28 were rejected by the guarded pair filter. Invalid self-links failed validation. A finite path sum agreed with the matrix inverse response to within 1e−12. See final/audit.log. An independent QR implementation using R model fits enumerated all 24 permutations for each of six small systems. The C++ optimum matched within 1e−9 and maximum coefficient discrepancy was 7.78e−16 or less. The audit is in a-controls/check_search.R.

## Reference and contrasts

The reference compiles a small C++17 R extension. It collects centered cross-products per cohort. For each candidate X subset it selects up to two background members from the first blanket by pooled penalized regression. It then profiles innovations per cohort and iterates shared coefficient fits with inverse residual variance weights. A subset minimum transform and sink dynamic program optimize the order for these local scores. Exactness concerns the order for the resulting scores alone. It implies neither causal identifiability nor global maximization of the continuous likelihood. The second stage reconsiders upstream candidates using both blankets and fits the admissible signed DAG. Graph size is penalized. This is a finite-sample extension of the library, and it makes no soundness claim about its proposed order.

* nop leaves the package untouched.
* standalone_bypass builds and runs a separate RDS network estimator on smoke inputs. Its residual regressions never enter the integration hooks.
* decoupled_or_static orders by upstream explained fraction then fits strongest eligible residual predictors with a fixed significance screen.
* strong_competent_baseline searches all permutations implicitly with the same subset optimization and joint sparse Z/X model search under pooled Gaussian BIC. It refits retained effects with iterative cohort weights. It sees all panels, both screens and the exact mask.
* adjusted_profile models variance shifts even during order selection. It projects all measured Z out jointly, searches exact subset orders on cohort residual cross-products and refits under the final mask with local Z candidates. The two advanced controls test the value of different couplings.

## Reproduction

Use the authorized CPU image and local config build_task from the authoring directory with a and t set to the two absolute directories. full.sh runs each requested name in a new network-disabled container with two CPUs, the four two-thread environment settings, a 3 GiB memory limit, automatic removal and read-only grading materials. The Harbor 0.28.0 task loader accepted the layout. Execution used direct Docker verification. Neither a GPU nor a separate verifier service is required.

An early pilot counted missed indirect pairs but credited shortcuts and had 28.6% headroom on a separate seed. The final indirect loss measures both false and missing indirect-only claims. Pilot results under initial/ do not contribute to the final scores. At 72 systems per regime, the worst false discovery fraction varied from 0.212 to 0.252, too widely for a shared 15–24% margin. We doubled replication across all regimes. The development suite combines the earlier 8443 and 21639287 streams. The first independent run used two new streams 432918 and 913785. Its worst false ancestry fraction of 0.24549 passed the initial 0.284 ceiling with only 13.56% margin. The ceiling was changed to 0.291 before repeating both runs. All other ceilings and the solver stayed fixed. A further held-out pair 7835104 and 2931713 was reserved for verification after calibration. Only the stream list differs between the three graders. All ceilings are inclusive.

The solver never saw the graph-generating seeds, labels, or numerical scores as inputs. Per-system errors are expected. The margins describe these finite suites and are not distribution-free error bounds. One superseded pilot overlapped an edit to the mounted grader and terminated during parsing. Its results are excluded. The final runs used fixed files.

The five pooled limits are the binding performance axes. On both the development and independent suites every worst-regime margin also fits the target band. On the extra holdout, the worst missed-ancestry rate of 0.18859 has 26.33% headroom. This is the one margin above 24% on the additional check. The ceiling stays fixed to preserve the holdout. All other holdout margins fit 15–24%.

To reproduce from this authoring directory, with the shared base image already loaded, use the following commands.

```bash
a=$PWD
t=$(realpath "../../tasks/$(basename "$a")")
. ./config
build_task
./full.sh dev1 dev2 unseen1 unseen2
./holdout.sh holdout1 holdout2
./full.sh nop standalone_bypass decoupled_or_static strong_competent_baseline adjusted_profile
python3 report.py
docker rmi -f "$tag"
```


## Reference calibration

All five axes are losses. Headroom is 100 × (ceiling − observation) / ceiling. Worst means the largest of twelve regime losses separately on each axis. Logs retain eight significant digits. The verifier uses unrounded scores.

| Scope | Loss | Limit | Development | Margin | Independent | Margin | Held out | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pooled | Missed ancestry | 0.172 | 0.1379613 | 19.79% | 0.1411601 | 17.93% | 0.1382671 | 19.61% |
| pooled | False ancestry | 0.231 | 0.1845946 | 20.09% | 0.1867861 | 19.14% | 0.1823738 | 21.05% |
| pooled | Direct error | 0.518 | 0.4155820 | 19.77% | 0.4184009 | 19.23% | 0.4158615 | 19.72% |
| pooled | Response error | 0.512 | 0.4108167 | 19.76% | 0.4127305 | 19.39% | 0.4107822 | 19.77% |
| pooled | Indirect F1 loss | 0.343 | 0.2737128 | 20.20% | 0.2784661 | 18.81% | 0.2726747 | 20.50% |
| worst | Missed ancestry | 0.256 | 0.2067364 | 19.24% | 0.1996974 | 21.99% | 0.1885935 | 26.33% |
| worst | False ancestry | 0.291 | 0.2223314 | 23.60% | 0.2454874 | 15.64% | 0.2316677 | 20.39% |
| worst | Direct error | 0.640 | 0.5124544 | 19.93% | 0.5284725 | 17.43% | 0.4981971 | 22.16% |
| worst | Response error | 0.628 | 0.4988863 | 20.56% | 0.5149512 | 18.00% | 0.4879188 | 22.31% |
| worst | Indirect F1 loss | 0.439 | 0.3437183 | 21.70% | 0.3698404 | 15.75% | 0.3627255 | 17.37% |

Each run met the discrete checks on 1,728/1,728 systems. There were zero schema, tier, mask, graph cycle, out-of-range or parent-cap violations and zero failed regimes. These are hard invariants with no tolerance.

| Fresh container | Reward | Elapsed s | Timeout factor | Cgroup peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 68.604 | 8.75× | 504.2 |
| dev2 | 1.0 | 64.817 | 9.26× | 504.1 |
| unseen1 | 1.0 | 59.835 | 10.03× | 504.6 |
| unseen2 | 1.0 | 67.696 | 8.86× | 504.2 |
| holdout1 | 1.0 | 73.648 | 8.15× | 503.8 |
| holdout2 | 1.0 | 64.557 | 9.29× | 504.2 |

Elapsed times cover the R verifier including generation, worker, replay and scoring. Memory is the entire container peak including compilation. Time is reported for capacity only. CPU only, no device memory.

## Controls

| Implementation | Reward | Miss | False | Direct | Response | Indirect | Regimes failing | ≥2 limits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 1.0000000 | 0.0000000 | 1.0000000 | 1.0000000 | 1.0000000 | 12/12 | 12/12 |
| standalone_bypass | 0.0 | 1.0000000 | 0.0000000 | 1.0000000 | 1.0000000 | 1.0000000 | 12/12 | 12/12 |
| decoupled_or_static | 0.0 | 0.6534587 | 0.6725484 | 1.1653977 | 1.1953943 | 0.8225577 | 12/12 | 12/12 |
| strong_competent_baseline | 0.0 | 0.2701081 | 0.3849355 | 0.6237367 | 0.6303471 | 0.4853073 | 12/12 | 9/12 |
| adjusted_profile | 0.0 | 0.2177324 | 0.2596949 | 0.5210460 | 0.5207545 | 0.3727052 | 5/12 | 2/12 |

The main strong control exceeds every pooled ceiling. The table lists all per-regime failures for its development run.

| Regime | Miss | False | Direct | Response | Indirect | Failed ceilings |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0.252041 | 0.363742 | 0.550787 | 0.557097 | 0.468692 | False ancestry, Indirect F1 loss |
| 2 | 0.216279 | 0.313046 | 0.558147 | 0.558297 | 0.386797 | False ancestry |
| 3 | 0.275362 | 0.385848 | 0.631761 | 0.636075 | 0.516480 | Missed ancestry, False ancestry, Response error, Indirect F1 loss |
| 4 | 0.304953 | 0.396159 | 0.690656 | 0.690584 | 0.492593 | Missed ancestry, False ancestry, Direct error, Response error, Indirect F1 loss |
| 5 | 0.312290 | 0.464964 | 0.653760 | 0.666151 | 0.615278 | Missed ancestry, False ancestry, Direct error, Response error, Indirect F1 loss |
| 6 | 0.250684 | 0.349025 | 0.616905 | 0.621991 | 0.419959 | False ancestry |
| 7 | 0.193520 | 0.386613 | 0.591991 | 0.609797 | 0.492898 | False ancestry, Indirect F1 loss |
| 8 | 0.305865 | 0.439121 | 0.596687 | 0.611093 | 0.533346 | Missed ancestry, False ancestry, Indirect F1 loss |
| 9 | 0.298155 | 0.410145 | 0.704919 | 0.700343 | 0.540290 | Missed ancestry, False ancestry, Direct error, Response error, Indirect F1 loss |
| 10 | 0.262566 | 0.347415 | 0.569863 | 0.582692 | 0.432729 | Missed ancestry, False ancestry |
| 11 | 0.225017 | 0.361986 | 0.538280 | 0.555346 | 0.422196 | False ancestry |
| 12 | 0.344616 | 0.416199 | 0.738914 | 0.740586 | 0.562431 | Missed ancestry, False ancestry, Direct error, Response error, Indirect F1 loss |

All controls reached numerical grading. The grading process returns failure on over-limit values, leaving reward 0.0. Full traces are in final/. These are mechanical controls. No trial of a named frontier agent has been run.
