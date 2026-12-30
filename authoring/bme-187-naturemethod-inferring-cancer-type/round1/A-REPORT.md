# Role A engineering report, Round 1

## Result

Both suites scored 1.0 twice. The maximum worker time left a 5.28× margin against 480 seconds. The full verifier retained 5.74× against 600 seconds, or 5.61× including container startup, solution installation and container removal as measured by the wrapper. All five pooled ceilings and all six individual regime risks had 16.73% to 22.19% headroom. All six negative controls scored 0.0. This is a mechanical discrimination result. There has been no new frontier-model trial or independent Round 1 Role B evaluation.

## Why the previous solution fails

The archived solver compressed four unconditional arrays into six histories per patient. Shared calibration and the biological definitions still apply. The assay archive now has to preserve the joint distribution of the three seeding indicators and support posterior inference throughout a specimen's lifetime. The marker selection criterion counts pairs of eligible labeled trees. Deduplicating equal scores changes those counts. Correlated specimen quality, outcome-dependent assay order and irreversible consumption make later evidence depend on earlier results. Conditioning on a branch changes relative probabilities across marker combinations. Cancellations in the baseline marginal errors need not survive this change. A clone pair can have incorrect joint activity even when both single-clone probabilities are right.

Each archive is submitted only once. All 15 observation prefixes are scored from those same submitted weights. The shared capacity of 288 rows for 24 patients, with a local limit of 20, makes allocating an extra history to one patient a decision that can constrain another. Both runtime and memory are bounded. No access to future results or hidden assay draws is available. This is an exhaustive prospective stress test with fixed assay laws.

The benchmark retains the upstream CPU tree expansion, strict witness cutoff, multigraph parsimony, ancestral recurrences, biological scores, batch Pareto filter and cohort calibration. The driver and immutable module prefixes are unchanged. Every selected history is passed through the supplied scoring code. The serial assays and limits are synthetic research extensions. See PROVENANCE.md and UPSTREAM-LICENSE for the code locations and scope. No clinical samples, external profiles or model weights enter the task.

## Reference implementation and independent checks

The compiled tree search charges excess costs above conditional subtree minima. It tracks directed routes and ancestor masks and retains distinct labelings through strict dominance pruning. The native Pareto filter selects surviving score triples. The calibration fit accounts for multiplicity and optimizes on the closed simplex.

The archive solver centers features within each signature. Given conserved signature mass, the full distribution determines every prefix normalizer. Summing outer products of the normalized likelihood vectors with the contract's prefix weights gives a small quadratic form coupling the eight signatures. A three-start search uses within-signature exchanges, incremental support additions and constrained mass refits. It generates alternative sizes per patient. A finite budget optimization then chooses one option per patient. The discrete approximation is heuristic, with no assertion of global optimality.

The grader is a Round 1 adaptation of the earlier independent reference. Its C++ search uses an absolute subtree-cost bound and counts repeats by union of ancestral sets. It recomputes calibration and checks the returned labelings, certificates and marker mass against the complete population. It traverses the observation tree with separate quality masses and computes the two sets of normalized posterior expectations directly. It also scores valid panels when the mass check fails. Reference targets are independent of the submitted solver and its predictions.

The private audit independently enumerated 31,509 assignments on 96 small trees. Of these, 8,774 contained ancestral repeats. Both searches matched all 204 eligible labelings, and recurrence counts agreed exactly. Direct enumeration of history pairs verified marker ties. A reversed distribution check compared all five posterior errors and signature discrepancies. Summation of full-path probabilities verified all 120 prefix likelihoods across eight signatures. The audit also checked normalized samples and complete witness coverage on both scored suites, all boundary cases and temporal fixtures. It caught an overfilled sample in a cutoff fixture and an absent site in the parallel recurrence fixture. Both were corrected before the final matrix. The scored patient banks and all limits remained unchanged.

## Workload and execution

The prescribed ARM64 compbio-gpu base runs on two CPUs with no GPU request. The image tag is bmebench-a-bme-187-naturemethod-inferring-cancer-type:r1. Each Docker run uses automatic removal, two cores, all four specified thread caps of two, a 3 GiB memory and swap ceiling, offline networking and an exit trap. The grader runs numeric libraries with one thread per process. The public smoke case is a single shape check.

The main bank uses seed 48103. Seed 798413 was generated after the limits were fixed. Each bank has 30 cohorts of 24 patients in six regimes. All 1,440 scored patient seeds are distinct. Fixed interface fixtures and direct recurrence audits are common to both. Private sampling stratifies by topology, observation and prior settings, selecting populations of 320–3,500 eligible histories with multiple parsimony triples. A subset of the return regime must have ancestral repeats on the front. Sampling uses only the inputs and reference populations. Early pilot runs used 18 cohorts. The final five cohorts per regime stabilize the regime estimates.

| Run | Reward | Checks | Worker s | Verifier s | Full s | Worker peak MiB | Output bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev-A | 1.0 | 57/57 | 90.850 | 104.598 | 107 | 626.15 | 1,025,318 |
| dev-B | 1.0 | 57/57 | 83.565 | 96.988 | 99 | 622.97 | 1,025,318 |
| validation-A | 1.0 | 57/57 | 80.273 | 94.177 | 96 | 622.51 | 1,027,959 |
| validation-B | 1.0 | 57/57 | 65.511 | 76.156 | 79 | 621.9 | 1,027,959 |

Development had 611,282 eligible histories and 8,640 submitted rows. Panels ranged from 8 to 20 rows. 262 patients used more than 12 rows. Maximum calibration and joint mass errors were 4.36e-07 and 5.8e-08. The two scored-output SHA-256 hashes matched at `9dc25833a62e9dbf90131f9b2961c19d571d9271bfbdb78e85171e08d6db5d19`.

Validation had 616,435 eligible histories and 8,640 submitted rows. Panels ranged from 8 to 20 rows. 256 patients used more than 12 rows. Maximum calibration and joint mass errors were 5.2e-07 and 2.14e-07. The two scored-output SHA-256 hashes matched at `ef867b8f199926ee47ce95330b9332aaa8d73d12455c550369e7d1463a81385c`.

## Acceptance margins

Headroom equals 100 × (1 − value / limit). The six risk values already include the contract's scales and regime factors. Tolerances for exact model reproduction, hard capacity limits and resource budgets are independent checks.

| Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| Origin | 0.142 | 0.1138923 | 19.79% | 0.1148692 | 19.11% |
| Seeder | 0.0915 | 0.0737567 | 19.39% | 0.0739979 | 19.13% |
| Route | 0.135 | 0.1054339 | 21.90% | 0.1076825 | 20.24% |
| Carrier | 0.113 | 0.0906365 | 19.79% | 0.0911419 | 19.34% |
| Joint seeding | 0.0915 | 0.0736743 | 19.48% | 0.0742084 | 18.90% |
| Organ preference | 1 | 0.7903656 | 20.96% | 0.8327313 | 16.73% |
| Ancestral return | 1 | 0.8065306 | 19.35% | 0.7959570 | 20.40% |
| Multifurcation | 1 | 0.7999428 | 20.01% | 0.8136533 | 18.63% |
| Parallel spread | 1 | 0.8045477 | 19.55% | 0.7962645 | 20.37% |
| Scale and threshold | 1 | 0.8084902 | 19.15% | 0.7781400 | 22.19% |
| Calibration contrast | 1 | 0.7907578 | 20.92% | 0.8178321 | 18.22% |

## Preserved winner and controls

recover.py replays the file edits from trajectory steps 10, 11, 12, 16, 35, 46, 53 and 59 of the recorded winning trial on the original starter. The four resulting files are in a-controls/r0_winner. The replay against the archived Round 0 verifier received 1.0 with 32/32 checks and reproduced all four original errors (0.037485, 0.020838, 0.011717, 0.019364) and maximum risk 0.536166. The same sources and signatures run unchanged against Round 1.

| Control | Reward | Passed | Origin | Seeder | Route | Carrier | Joint | Patients failing mass | Regimes over risk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 19/57 | 0.233810 | 0.162564 | 0.270700 | 0.195601 | 0.145602 | 720 | 6 |
| strong_competent_baseline | 0.0 | 50/57 | 0.271070 | 0.174351 | 0.193386 | 0.237610 | 0.136734 | 0 | 6 |
| decoupled_or_static | 0.0 | 50/57 | 0.176409 | 0.105249 | 0.247746 | 0.134870 | 0.094998 | 0 | 6 |
| two_stage | 0.0 | 56/57 | 0.127906 | 0.080672 | 0.147352 | 0.098744 | 0.080057 | 0 | 0 |
| standalone_bypass | 0.0 | 55/57 | 0.113892 | 0.073757 | 0.105434 | 0.090637 | 0.073674 | 0 | 0 |
| nop | 0.0 | 1/10 | — | — | — | — | — | — | — |

The winner passed the recurrence audits and calibration. Its 720 joint mass failures, five pooled failures and six regime failures are independent of interface compatibility.

The strong baseline computes the same exact population, calibration, adaptive observation likelihoods and signature constraints as the oracle. It starts with one weighted medoid per signature and greedily adds representatives to minimize weighted nearest-representative distortion, with a bounded candidate list for large classes. It then jointly refits positive weights against all epochs. All 30 functional cohort checks passed. The distortion objective still lost posterior information in every regime.

The static control keeps marker conservation, calibration, multi-start exchanges and shared allocation while fitting unconditional moments. The two-stage control uses all prefixes through the second assay. It passed 56 of 57 checks, including all six regime ceilings. Its pooled route error of 0.147352 exceeded 0.135. This isolates the effect of ignoring the third assay and demonstrates that the pooled test adds discrimination. The standalone control computes correct predictions and replacement certificates with a separate scorer. Only the immutable driver checks reject it. The untouched starter fails at the missing implementation.

| Regime | Winner | Strong | Static | Two stages |
|---|---:|---:|---:|---:|
| Organ preference | 1.75658 | 1.91303 | 1.36444 | 0.91490 |
| Ancestral return | 1.77913 | 1.97686 | 1.61932 | 0.96599 |
| Multifurcation | 1.70993 | 2.03331 | 1.15948 | 0.88211 |
| Parallel spread | 1.71585 | 1.94976 | 1.41758 | 0.92508 |
| Scale and threshold | 1.78318 | 1.81293 | 1.32309 | 0.90076 |
| Calibration contrast | 1.67508 | 1.74278 | 1.13921 | 0.86789 |

## Reproduction

For a complete serial rerun use `./verify-round.sh`. For individual runs build with `./run.sh build` here. The commands `./run.sh oracle final-dev-A` and `./run.sh oracle final-validation-A 798413` exercise the two banks. Replace A with B for repeats. The retained validation bank can be regenerated using `./run.sh generate bank-798413 798413`. The main bank is tests/bank.py. Regenerate a comparison with `./run.sh generate train 48103`. Use `./run.sh audit independent` for the exhaustive checks and `./run.sh replay replay` for the archived positive replay. For controls pass the table name as the first argument and the corresponding results/matrix.json label as the second. Run `python3 check.py` to enforce the receipts, exact hashes, margins and runtime gates. The verifier is tests/test.sh in every acceptance run. The run logs and full-precision per-regime values are preserved in results. The task manifest is results/task.sha256. After verification remove the temporary tag with `docker rmi -f bmebench-a-bme-187-naturemethod-inferring-cancer-type:r1 || true`.

The public handoff lists the eight public hashes. The complete task tree passed the anonymity scan. Keep prior B and C reviews as historical Round 0 records. The next independent review should use the new public contract.
