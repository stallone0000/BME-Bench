# Round 0 engineering report

## Decision and scope

The transfer stage fits on CPU in the authorized ARM64 neuro-signal image. I omitted GPU allocation and Compose. The installed container has Python 3.12, PyTorch 2.14.1 and SciPy 1.18.1. No additional packages, pretrained weights or hospital records were downloaded. Harbor 0.28.0 parsed task.toml. Execution evidence below comes from Docker using the exact test entry point for dev and the same grading function with a different seed range for stress. There was no live frontier-agent trial.

The benchmark starts at the paper's frozen description interface. It exercises concept refinement and uncertain retrieval for an external vocabulary, the interoperability problem motivated by the paper. It does not reproduce the upstream text training, full hospital pretraining or clinical outcome claims. The paper and checkout are symlinks. See PROVENANCE.md for the equation map and attached MIT notice, which must accompany the private distribution outside the anonymous workspace.

## Execution path

The public source retains the original Encoder, Model, drop_feature and EhrEmbeddings definitions. The AST comparison in audit.py checks each retained definition against the checkout. The CPU implementation replaces the unavailable graph extension with a normalized dense convolution for the small graphs. Each hospital gets a two-layer encoder initialized near identity. Its three updates alternate symmetric contrastive steps on feature-masked, edge-dropped views with softmax KL steps against the description features. The result is the only concept feature table delivered to the inference callbacks. Age, visit, record and domain metadata enter the embedding layer on the same visit tensor. Summaries receive those composed tokens as an optional input. The oracle uses the graph features and exact visit identities to preserve variant counts.

A profiled pair in a-controls/check_operators.py executed 20 Encoder forwards, 6 Model.loss calls, 6 Model.kl_loss calls, 2 EhrEmbeddings forwards, 2 summaries and a single crosswalk. The batched and unbatched contrastive implementations agreed within 1e-12. Full enumeration of free assignments on independent small matrices agreed with the oracle marginal calculation to under 2e-15. The frozen prefix and worker checks precede evaluation. A separate scoring process keeps the target permutations and raw reference features out of the worker input. This is an integration check, not a security sandbox against arbitrary root code.

## Biomedical phantom and oracle

Each pair has 12 specialty panels with 480 concept nodes at each site. A latent condition stage and care pathway couple the disorder subtype, drug strength, assay decile and procedure variant. Each visit includes a follow-up day with persistence, remeasurement and treatment changes. The sites have independent admissions, prevalence tilt, prescription shifts, documentation noise and missing or extraneous relations. The two description spaces differ by unknown rotation and domain effects. The benchmark has 12 distinct parameter profiles, covering case mix, treatment protocols, lab instability, ontology dropout, domain distortion, terse text, limited admissions, broad pathways, formulary changes, assay migration, acuity shift and concurrent coding changes. All targets are catalog correspondences, never patient outcomes.

The oracle compensates for neighborhood mixing, retains conditional utilization by domain and estimates serial assay transitions separately. It fits an orthogonal site alignment with the current family's inferred links withheld. Neighbor support and transported co-occurrence distributions then update its match evidence. It marginalizes injective assignments by subset dynamic programming and estimates assay order probabilities over complete anchored paths. The feedback of uncertain links into the next alignment controls mistakes that a one-pass match would propagate. The scores penalize both overconfidence and excessive spreading. Reference-space error uses the actual eight-event admission after uncertain lookup.

The initial two seed ranges start at 137 and 793581203. The latter was held out of algorithm development. Both use the same regime definitions with independently generated catalogs, relations and cohorts. Both ranges informed the final safety ceilings. Earlier calibration also used an auxiliary seed range starting at 938321. A separate blind suite starting at 38002571 was generated after the initial ceilings and the final implementation were locked. No hidden seed, label, generator or score function is used by the solution. The task specifies panel, day and ID boundaries, missing codes, exact anchor exclusions, no censoring or padding, retrospective access and equal weighting before the final root. The single public smoke example has no scoring oracle.

## Control design

* nop leaves both modules unimplemented.
* standalone_bypass supplies a functional independent raw-array matcher and leaves both upstream extension sites untouched. As with nop, the integration check rejects it before any quality scoring.
* decoupled_or_static fits an anchored orthogonal mapping from family means and centered variants, then independent probabilistic matches.
* strong_competent_baseline combines iterative orthogonal alignment, graph neighborhood transport, variance-stabilized admission co-occurrence, enumeration of anchored serial lab orders, annealed doubly normalized soft assignment and damping. It handles the same exact pins and all sites. It uses neither the reference implementation nor hidden targets.

## Runtime correction and final guard

Preliminary concurrent validation under shared load took up to 123.90 seconds on the initial two suites, exceeding the engineering target. The final worker limits dense CPU operations to one thread within the assigned two-core quota. The final guard includes a large-error surcharge on assay displacement because a fixed overall ordinal norm can mask a long tail of clinically substantial displacements. This guard uses the same five component measures. The outputs are deterministic on the benchmark host. Runtime is diagnostic and subject to contention.

## Independence and threshold calibration

The algorithm and all observations were fixed before the third suite. The first test on that suite passed all gates with the original limits. Its largest joint ordinal norm was 0.318045 against 0.366, giving just 13.10% headroom. Across the three suites I recalibrated the public limits for that norm (0.3745), per-regime log loss (0.605), per-regime large-error mass (0.069) and pooled assay displacement (0.0635). The latter three tighten the limits. No score formula, solver, fixture or seed changed. The repeatability evidence uses full inference runs. The final inequalities were also checked from unrounded outputs for every run. The third suite is independent of model development and informed the final threshold calibration. Margins below describe the observed suites, with no guarantee for arbitrary new distributions.

The final build reran the full dev suite (finaldev), independent suite (unseen2) and strong control with the revised limits. The initial and final solution outputs match byte for byte. To verify the final limits independently on all recorded results, run `bash rescore.sh` with the dev image available. It recomputes each per-regime safety value from the component errors, checks pooled aggregation and applies the shipping thresholds. See logs/rescore for full precision checks. The measured time in the table excludes Docker startup and installation of the solution.

## Verification runs

| Suite | Reward | Verifier seconds | Cgroup peak bytes | SHA-256 of all output arrays |
| --- | --- | --- | --- | --- |
| dev1 | 1.0 | 83.28 | 510578688 | db3f94095712aae3e32db5e4abec43e7adef655136dd0b7b84035664756684f2 |
| dev2 | 1.0 | 79.517 | 511504384 | db3f94095712aae3e32db5e4abec43e7adef655136dd0b7b84035664756684f2 |
| unseen1 | 1.0 | 83.104 | 508977152 | 81bbbd76060692f793e9a2816a5d65c80db56df635346d6aecd997aa9d4a5912 |
| unseen2 | 1.0 | 76.19 | 509243392 | 81bbbd76060692f793e9a2816a5d65c80db56df635346d6aecd997aa9d4a5912 |
| blind1 | 1.0 | 83.419 | 507662336 | 2185f8135e8d180da1ad220a4a83ddff7083d8aa7ae6591c22d5f3505274338f |
| blind2 | 1.0 | 86.022 | 507727872 | 2185f8135e8d180da1ad220a4a83ddff7083d8aa7ae6591c22d5f3505274338f |
| finaldev | 1.0 | 75.34 | 511479808 | db3f94095712aae3e32db5e4abec43e7adef655136dd0b7b84035664756684f2 |

The maximum measured time left 6.97× timeout headroom. No GPU was attached.

## Limits and headroom

Headroom is 100 × (limit − observed) / limit. Worst means the maximum of each individual regime statistic. A maximum may come from a different regime in each column.

| Scope | Metric | Ceiling | Dev | Margin | Independent | Margin | Blind | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | Log loss | 0.3 | 0.241508 | 19.50% | 0.243486 | 18.84% | 0.247080 | 17.64% |
| pooled | Drug Brier | 0.158 | 0.126587 | 19.88% | 0.128113 | 18.92% | 0.132474 | 16.16% |
| pooled | Assay displacement | 0.0635 | 0.052234 | 17.74% | 0.051049 | 19.61% | 0.048523 | 23.59% |
| pooled | Large ordinal mass | 0.042 | 0.034629 | 17.55% | 0.033351 | 20.59% | 0.034737 | 17.29% |
| pooled | Lookup RMSE | 0.138 | 0.110093 | 20.22% | 0.112143 | 18.74% | 0.113236 | 17.94% |
| worst | Log loss | 0.605 | 0.509858 | 15.73% | 0.469731 | 22.36% | 0.461084 | 23.79% |
| worst | Joint ordinal norm | 0.3745 | 0.284838 | 23.94% | 0.305714 | 18.37% | 0.318045 | 15.07% |
| worst | Large ordinal mass | 0.069 | 0.056021 | 18.81% | 0.058327 | 15.47% | 0.052473 | 23.95% |
| worst | Lookup RMSE | 0.2 | 0.159384 | 20.31% | 0.163290 | 18.36% | 0.161070 | 19.47% |
| worst | Displacement plus surcharge | 0.156 | 0.127290 | 18.40% | 0.122342 | 21.58% | 0.122329 | 21.58% |

Each suite covers 144 pairs and 55,296 unresolved rows. The reference passed all 144 shape, probability, exact pin and forbidden-column checks and all 60 regime inequalities per suite. Binary requirements have no percentage margin.

## Controls on the dev suite

| Control | Log loss | Brier | Decile | Large mass | RMSE | Failed regimes | At least two breaches | Reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | — | — | — | — | — | — | — | 0.0 |
| standalone_bypass | — | — | — | — | — | — | — | 0.0 |
| decoupled_or_static | 1.937831 | 0.734691 | 1.333883 | 0.335998 | 0.312877 | 12 | 12 | 0.0 |
| strong_competent_baseline | 0.308416 | 0.174208 | 0.110856 | 0.052188 | 0.116335 | 8 | 8 | 0.0 |

The strong baseline violated 4 pooled ceilings, failed 8 regimes and breached two or more local limits in 8. Both ordinal guards depend on displacement. The five pooled scores and individual regime errors below expose that overlap.

| Regime | Log loss | Brier | Decile | Large mass | RMSE | Local breaches |
| --- | --- | --- | --- | --- | --- | --- |
| admission_mix | 0.386946 | 0.179404 | 0.149371 | 0.054528 | 0.121719 | 2 |
| order_set_change | 0.259802 | 0.206205 | 0.108915 | 0.054713 | 0.114162 | 2 |
| lab_instability | 0.153425 | 0.087770 | 0.114140 | 0.035939 | 0.091569 | 0 |
| thinned_ontology | 0.434846 | 0.247451 | 0.137435 | 0.064916 | 0.139089 | 2 |
| specialty_transfer | 0.317058 | 0.161780 | 0.118925 | 0.051890 | 0.108548 | 2 |
| terse_descriptions | 0.126333 | 0.083738 | 0.043233 | 0.021750 | 0.082295 | 0 |
| small_ward | 0.464665 | 0.229781 | 0.145924 | 0.071844 | 0.124025 | 3 |
| multimorbidity | 0.295593 | 0.168842 | 0.127444 | 0.068468 | 0.113159 | 2 |
| formulary_gap | 0.333066 | 0.181520 | 0.111640 | 0.054496 | 0.125342 | 2 |
| assay_migration | 0.254435 | 0.152144 | 0.073013 | 0.045096 | 0.112259 | 0 |
| low_acuity | 0.293429 | 0.190949 | 0.117855 | 0.056442 | 0.112131 | 2 |
| coding_transition | 0.381397 | 0.200908 | 0.082376 | 0.046173 | 0.138554 | 0 |

## Reproduction

Build the environment with the assigned dev tag. From this authoring directory run `bash verify.sh`, `bash blind.sh` and `bash controls.sh`. The runner uses disposable offline containers with a 3 GiB cgroup cap, two CPUs and the four required thread environment variables set to two. The small dense worker limits its numerical pools to one thread. See `logs/` for per-regime scores, checksums, timings and memory. Earlier concurrency diagnostics are in `logs/pre/`. The task image is removed after verification.
