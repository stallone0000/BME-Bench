# Role A · Round 1 · Bilateral elective planning

Ready for independent Role B review. The archived winner passes 590/590 on Round 0. On the new verifier it scores 0.0. All five negative controls fail in Docker. The reference passes all 320 checks on each of six runs. Across the three distinct suites, every one of the 105 individual means has 16.73% to 23.85% headroom. The slowest reference run took 32.239 seconds, giving 17.68× against the inner 570-second limit.

## Grounding and escalation

This remains one T10_TDST CPU task. The graph, modality model, bilateral prior and posterior, unilateral priors, two editable modules, interfaces, paired draws, and all 256 joint omission events are retained. The graph and model sources match the archived starter. See PROVENANCE.md for the upstream checkout, study mapping and limits. Its license remains in tests/NOTICE. The dose engine and dynamic organ scan are engineering phantoms with no patient data or clinical claims.

The original solver priced the eight lowest subregion doses. That loses the location of function in a partially spared organ. Each patient now has a latent normalized reserve map per structure and a transient blood-pool map. Each projection mixes tissue compartments and structures. A short washout window, changing gain and offset, unknown spatial correlation, dead bins and heavy-tailed streaks complicate the separation. Only the physical observation model and available measurements are public. The grader holds the latent map outside the case and scores what was actually irradiated.

A candidate must protect a common eight of twelve subregions across offsets in each structure while meeting the original per-sample limits. Shaped fields can treat adjacent levels together. More economical paths can cost organ dose, and obliques can cost cord dose and setup robustness. Every subregion counts toward its organ's functional loss. Partial coverage of omitted levels now reduces a posterior-weighted squared deficit. Credible geographic risk still depends on the mask alone. This separates the prescription decision from the continuous disease-control incentive. On development, 17 of 240 plans touched the volume cut point within dose tolerance and 240 delivered over 0.1 guaranteed dose to at least one omitted level.

Six independent regimes vary spread, missing or discordant scans, acquisition quality, path sharing, setup sensitivity and cord pressure. Each contains 40 cases, balanced between two minimum prescription sizes. The 320 checks comprise 30 integrity and evidence checks, 12 boundary and repeat checks, 240 case checks, 30 regime means, five pooled means and three resource checks. The independent probability reference uses explicit state likelihoods and event indicators. Live method traces, input snapshots, finite float64 checks and dose recomputation are retained. The public smoke checks shapes only.

## Reference

The solver evaluates the supplied drainage graph for every paired draw. Subset masses recover miss probabilities. A robust nonlinear fit jointly estimates two compartment maps and frame responses using the known organ totals. The planner ranks candidate protected volumes from beam footprints and inferred reserve. It compares low-burden eligible masks in a common-fluence LP with a conservative piecewise-linear majorant of the quadratic deficit, an internal 0.43 target and organ envelope variables. It is a deterministic heuristic with a shortlist, without a global optimality or arbitrary-library feasibility guarantee. It uses no hidden regime labels, fixtures, patient identifiers, seeds or verifier imports.

## Replay and discrimination

The original trial edits are reconstructed by r1/recover.py from the archived starter, two recorded file-writing commands and all three patches. The three files are in a-controls/r0_winner with checksums in r1/winner.sha256. The archived replay reproduces the original recorded means exactly across all twelve regimes and five pooled losses. No API adapter is needed. The table below uses the Round 1 tests and frozen development seed.

| Control | Reward | Checks passed | Failed regimes | Ipsi | Contra | Swallow | Bath | Residual | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 1.0 | 320/320 | 0/6 | 0.011957 | 0.011760 | 0.011766 | 1.249076 | 0.429480 | 23.102 |
| r0_winner | 0.0 | 292/320 | 6/6 | 0.030681 | 0.032261 | 0.030975 | 1.217977 | 0.630628 | 63.38 |
| strong_competent_baseline | 0.0 | 299/320 | 6/6 | 0.024149 | 0.022519 | 0.022592 | 1.244471 | 0.429498 | 58.59 |
| decoupled_or_static | 0.0 | 299/320 | 6/6 | 0.031885 | 0.032418 | 0.033997 | 1.257541 | 0.429477 | 32.642 |
| standalone_bypass | 0.0 | 33/320 | 6/6 | — | — | — | — | — | 7.093 |
| nop | 0.0 | 25/320 | 6/6 | — | — | — | — | — | 2.413 |

The archived winner meets every case requirement, including dose volume, but misses the three functional ceilings and the residual ceiling in all six regimes and in the pool. This accounts for all 28 failures. The strong baseline uses the same posterior, robust delivery, candidate mask selection, and residual control. It calibrates each frame on a uniform phantom by iterative robust regression, then demixes both compartments by clipped ridge regression with total constraints. Its two-stage estimates steer dose to the wrong tissue despite physical feasibility. An earlier longer acquisition allowed this baseline to match the reference. Development therefore moved to a short acquisition with heterogeneous background correlations. The static control uses uniform reserve, a minimum-size lowest-miss mask and the same delivery constraints. The standalone control computes exact direct products and carries the full planner, but fails live upstream call checks. The no-op leaves the starting files intact. Incomplete scores are shown as dashes.

## Repeated Docker verification

All runs used the ARM64 image built as bmebench-a-bme-219-physicsinmed-modeling-bilateral-ly:r1, network disabled, 3 GiB, two CPUs and the four two-thread environment caps. The task verifier ran via tests/test.sh. This is direct Docker verification. The archived B and C reviews and any prior Harbor results cover Round 0 only. No Round 1 Harbor or new model-gate outcome is implied.

| Run | RNG base | Reward | Seconds | CPU seconds | RSS MiB | Cgroup MiB | Time ratio | Output digest prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| dev1 | 613859 | 1.0 | 23.102 | 10.1 | 89.3 | 58.3 | 24.67× | 812a7f004a0edced |
| dev2 | 613859 | 1.0 | 31.731 | 14.537 | 89.55 | 58.4 | 17.96× | 812a7f004a0edced |
| fresh1 | 115710380 | 1.0 | 28.692 | 16.428 | 89.18 | 58.3 | 19.87× | cc4829b3399cd97d |
| fresh2 | 115710380 | 1.0 | 22.894 | 14.286 | 89.45 | 58.4 | 24.90× | cc4829b3399cd97d |
| unseen1 | 852004148 | 1.0 | 32.239 | 18.04 | 88.89 | 58.2 | 17.68× | 5e5f195601c1145a |
| unseen2 | 852004148 | 1.0 | 26.695 | 11.964 | 89.0 | 58.2 | 21.35× | 5e5f195601c1145a |

A preliminary implementation made many small threaded matrix calls. One repeat took 145.529 seconds under load. The final verifier evaluates the event table in batches. The reference and two-stage control restrict their small reconstruction systems to one BLAS worker. This leaves the score definitions, ceilings, patient generation rules and seeds intact. The independent scalar and batched references agreed within 8e-16 on 111 cases, and a direct state-sum check of all five scores on 24 phantoms agreed within 6e-15. See r1/check.log and r1/comparison.json. The final timings above include the verifier, all inference, all planning and all checks.

Both held-out bases were drawn after calibration and retained for the performance rerun. Only the regime RNG base changes in the temporary verifier copy. Boundary and evidence probes remain fixed. Each pair has identical SHA-256 over all scored fields, posterior arrays, miss tables, weights and losses. The headroom below is 100 times one minus mean divided by its published ceiling. Each regime row uses the regime ceiling. Pooled rows use the tighter pooled ceiling.

| Run and group | Ipsi | Contra | Swallow | Bath | Residual |
|---|---:|---:|---:|---:|---:|
| dev1 · lateral_drift | 20.84% | 19.38% | 20.84% | 22.14% | 21.64% |
| dev1 · midline_dropout | 18.92% | 20.58% | 18.46% | 21.11% | 21.63% |
| dev1 · chain_streaks | 20.86% | 23.58% | 23.85% | 20.89% | 21.61% |
| dev1 · tail_discordance | 17.65% | 20.45% | 20.27% | 18.36% | 21.62% |
| dev1 · offset_washout | 18.16% | 18.31% | 20.69% | 19.67% | 21.64% |
| dev1 · cord_interference | 18.82% | 20.94% | 18.89% | 18.95% | 21.61% |
| dev1 · pooled | 17.54% | 18.89% | 18.85% | 18.63% | 18.35% |
| fresh1 · lateral_drift | 18.57% | 20.36% | 20.34% | 22.61% | 21.62% |
| fresh1 · midline_dropout | 20.93% | 22.85% | 19.42% | 20.10% | 21.62% |
| fresh1 · chain_streaks | 21.89% | 22.70% | 20.46% | 20.93% | 21.61% |
| fresh1 · tail_discordance | 18.13% | 18.90% | 19.15% | 19.36% | 21.61% |
| fresh1 · offset_washout | 21.35% | 18.74% | 19.92% | 20.82% | 21.62% |
| fresh1 · cord_interference | 20.32% | 22.60% | 18.81% | 18.56% | 21.62% |
| fresh1 · pooled | 18.55% | 19.39% | 18.02% | 18.84% | 18.34% |
| unseen1 · lateral_drift | 20.24% | 21.39% | 20.11% | 20.43% | 21.62% |
| unseen1 · midline_dropout | 20.29% | 20.88% | 20.34% | 19.95% | 21.63% |
| unseen1 · chain_streaks | 20.32% | 22.04% | 21.71% | 21.68% | 21.62% |
| unseen1 · tail_discordance | 20.64% | 16.97% | 21.54% | 18.51% | 21.61% |
| unseen1 · offset_washout | 16.73% | 16.79% | 18.41% | 18.57% | 21.62% |
| unseen1 · cord_interference | 20.30% | 18.84% | 19.60% | 19.17% | 21.62% |
| unseen1 · pooled | 18.09% | 17.82% | 18.63% | 18.15% | 18.34% |

## Reproduction

Run from this authoring directory. Build with the exact tag from the task environment directory. Run r1/replay for the archive, r1/run LABEL oracle BASE for each suite, or replace oracle with the control name and omit BASE for development. Use a new LABEL for a new run. The scripts clean up containers on exit. Remove the task-specific image when finished. The frozen evidence is under r1/final/<run>/ with results.json, reward.txt and peak. Run python3 r1/validate.py to check the control matrix and all unrounded margins. The frozen file checksums, build log, public digest manifest and private replay sources support independent review. Earlier calibration and historical snapshots are segregated under r1/design and r1/historical. Only the files listed in PUBLIC-HANDOFF.md belong in a blind review.
