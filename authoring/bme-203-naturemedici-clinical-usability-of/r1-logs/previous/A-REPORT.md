# Role A verification report

## Scope and fit

The runnable component is the upstream mixed-modality patient-bag network. It operates directly on 11 encoded baseline variables, 128 CT radiomic features, 768 slide embedding coordinates and four genomic indicators. The task starts after feature extraction, exactly where the repository consumes bags. The source and manuscript crosswalk is in PROVENANCE.md. No image foundation model, proprietary input, training, clinical efficacy claim or GPU is needed.

The extension is a counterbalanced retrospective reader study with two disjoint arms. The paper's actual usability study used repeated readings with a clinical-only model. This new engineering problem tests case-mix control for multimodal explanations. A pair shares center, sex and disease control. Exactly one goes to each arm. Each joint availability pattern must be split evenly. The binary decision simultaneously changes all four audit blocks.

Each phantom has 512 patients at five sites. Shared frailty, disease burden and immune variables drive performance status, log labs, metastases, response and failure time. Treatment line, site, era, modality access, latent imaging factors, genotyping, administrative censoring and coarsened event clocks vary. Frozen weights contain synthetic clinical loadings and seeded projections. They are not estimated patient predictors. The 12 populations cover a mixed reference, frail later-line cases, enriched high expression, restricted CT, sparse slides, sparse sequencing, high censoring, coarse tied times, reversed access gradient, elevated LDH, scanner drift and combined shifts. The null expectation of unadjusted random signs is not a pass criterion.

## Execution and checks

The public module preserves the upstream methods. The two added methods are the sole entry points. The grader hashes the frozen prefix and device helper, runs its own model, and sends weights and input tensors to a separate process. Hooks require actual encoders, decoders, attention and head to run. The grader independently evaluates the audited values and derives balance from its own tensors. No agent-supplied score is trusted for grading. The worker boundary prevents accidental mutation of reference data, not malicious root access. Clinical constraints here protect study composition, not patient treatment.

The verifier uses explicit tied event risk matrices, all six orders of optional tests, full forward calls and least-squares scaling. The solution uses grouped cumulative risk moments, cached latent means, marginal subset weights and a pseudoinverse. Their agreement checks censoring, equality at both landmarks, risk set ties, missing tests and all ordered decoder errors. There are 48 checked numbers per case. Every valid arm selection also passes binary shape, pair exclusivity and eight exact mask-count checks.

Each pair gives a directed edge between mask patterns. Exact balance means equal indegree and outdegree. The reference uses randomized closed trails, temporary degree penalties, temperature-controlled reversals and a four-edge exchange search with a Gram matrix, hashed equal-and-opposite count changes and an exact collision check. Scoring favors low total energy without sacrificing any block. The C++ search never reads test seeds or target assignments. One cohort has 2^256 orientations before constraints. A single marginal estimator does not resolve the coupled selection.

## Controls

The untouched starter and an independent working alternative module both miss required calls in the shipped class. The single-stage control computes the full audit and optimizes only the three classification endpoints with the reference search. The strong control uses the correct audit and residual normalization and 24 randomized feasible starts. It performs steepest descent over every legal one- and two-pair change and all directed triangles using exact block Gram deltas, varying the total versus maximum penalty. It keeps the best balanced candidate seen. All controls are in a-controls. They reuse identical common code from the solution where appropriate. The first, weaker reference was too close to this control in calibration. Search was strengthened before setting final bounds.

## Calibration history

An initial pilot gave too much weight to late event bands with little follow-up. The final public scale floor is relative to survival information across the same coordinate in other time bands. A subsequent 24-cohort pilot had sizable variation in individual population maxima across seeds and approached the runtime target under machine load. The final protocol uses 16 cohorts per population and four population guards. Each guard puts half its weight on its own score and half on the other three together. This preserves four distinct pooled objectives while also testing compound failure at one site mix. The limits were calibrated on measured scores. The stress inputs were unseen during solver development and the oracle was frozen before generating their results. The first run of the frozen oracle passed both suites under stricter ceilings. Safety ceilings and the pooled survival ceiling were adjusted for the requested margins. Logs with suffix 1 precede that adjustment. Logs with suffixes 2 and 3 use the final verifier. The stress suite tests generalization of the solver and was also used to check threshold calibration.

## Final mechanical results

Docker on ARM64, 2 CPUs, 3 GiB hard cap, network off, no GPU. Build the environment with tag bmebench-a-bme-203-naturemedici-clinical-usability-of:dev. From this directory run ./run.sh nop standalone_bypass decoupled_or_static strong_competent_baseline dev2 dev3 stress2 stress3. Each job uses a fresh container. The stress override changes only the cohort seed base from 7900100 to 93715600. Each suite uses 12 populations of 16 cohorts, or 98,304 patients and 4,718,592 audited floats. Raw run logs are in logs/. Timing is verifier Python elapsed time, including reference evaluation and the candidate subprocess. Cgroup memory.peak includes compilation and process overhead.

| Suite | Repeat | Reward | Seconds | 600 s ratio | Peak MiB | SHA-256 of all returned tensor bytes |
| --- | --- | --- | --- | --- | --- | --- |
| Dev | 1 | 1.0 | 67.18 | 8.93 | 868.2 | 46655be4ace6c14fdc06e1719c6f3e6fd8f1297dce20699498af81fd5265d913 |
| Dev | 2 | 1.0 | 54.36 | 11.04 | 865.2 | 46655be4ace6c14fdc06e1719c6f3e6fd8f1297dce20699498af81fd5265d913 |
| Fresh | 1 | 1.0 | 69.5 | 8.63 | 868.1 | bf3dfb52c7accb1aa52640f95159d07d55fa1a4aa7c862834e9d99f1184a885e |
| Fresh | 2 | 1.0 | 55.11 | 10.89 | 868.4 | bf3dfb52c7accb1aa52640f95159d07d55fa1a4aa7c862834e9d99f1184a885e |

All four runs pass the model usage, type, numerical, assignment and exact pattern locks. These invariants have no relative slack. Headroom is 100 × (limit − observed) / limit. Worst means the largest population safety score for that block. Lower is better.

| Aggregation | Axis | Limit | Dev | Margin | Fresh | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| pool | Endpoint | 0.0145 | 0.01171112 | 19.23% | 0.01141925 | 21.25% |
| pool | Survival | 0.01595 | 0.01260296 | 20.98% | 0.01289868 | 19.13% |
| pool | Reconstruction | 0.0152 | 0.01221397 | 19.64% | 0.01233723 | 18.83% |
| pool | Attribution | 0.0144 | 0.01112881 | 22.72% | 0.01189422 | 17.40% |
| worst | Endpoint | 0.0178 | 0.01476920 | 17.03% | 0.01420156 | 20.22% |
| worst | Survival | 0.019 | 0.01505564 | 20.76% | 0.01593389 | 16.14% |
| worst | Reconstruction | 0.0178 | 0.01397136 | 21.51% | 0.01480885 | 16.80% |
| worst | Attribution | 0.017 | 0.01347178 | 20.75% | 0.01399290 | 17.69% |

| Control | Reward | Lock | Endpoint | Survival | Reconstruction | Attribution | Populations missing ≥2 ceilings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | model calls | — | — | — | — | — |
| standalone_bypass | 0.0 | model calls | — | — | — | — | — |
| decoupled_or_static | 0.0 | balance | 0.00044876 | 0.54196635 | 1.01278992 | 0.96740609 | 12 |
| strong_competent_baseline | 0.0 | balance | 0.01733176 | 0.01933264 | 0.01822911 | 0.01729645 | 8 |

Strong baseline safety scores by population. The missed count uses the population safety ceilings, separately from pooled limits.

| Population | Endpoint | Survival | Reconstruction | Attribution | Missed |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.01876297 | 0.01918798 | 0.01875637 | 0.01829781 | 4 |
| 2 | 0.01541676 | 0.01565832 | 0.01604628 | 0.01565345 | 0 |
| 3 | 0.01762034 | 0.01823120 | 0.01852527 | 0.01858532 | 2 |
| 4 | 0.01737310 | 0.01885944 | 0.01804727 | 0.01794789 | 2 |
| 5 | 0.01864350 | 0.01881907 | 0.01904734 | 0.01812355 | 3 |
| 6 | 0.01519465 | 0.01557255 | 0.01564347 | 0.01511019 | 0 |
| 7 | 0.01978416 | 0.01996801 | 0.01931813 | 0.01880883 | 4 |
| 8 | 0.02101165 | 0.02143481 | 0.02057771 | 0.01996781 | 4 |
| 9 | 0.01809419 | 0.01872960 | 0.01835434 | 0.01831515 | 3 |
| 10 | 0.01903315 | 0.02037080 | 0.01899042 | 0.01936064 | 4 |
| 11 | 0.01674732 | 0.01718142 | 0.01717205 | 0.01690477 | 0 |
| 12 | 0.01602515 | 0.01769727 | 0.01681769 | 0.01649028 | 0 |

These tests establish discrimination against the measured baselines. No frontier agent or blind Role B pass was run by Role A.
