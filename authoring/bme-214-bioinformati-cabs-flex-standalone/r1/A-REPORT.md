# Role A · Round 1

**Ready for independent Role B verification.** The original winning files earned 1.0 on the archived suite and 0.0 on the new suite. The reference passed all 1,116 checks on each of three runs per seed. The strong control met inventory and profile requirements and exceeded quantitative limits in 8 of eight regimes.

## Task and upstream boundary

The task remains a single CPU analysis path on the ARM64 compbio-gpu base. The pinned checkout and line-level mapping are in PROVENANCE.md. I read the previous B report before editing. Its static multi-condition scores left the winning solver over 30% pooled slack on every axis. Both editable signatures and their fixed prefixes are unchanged. Weighted proper superposition, strict nonlocal contacts, observed representative extraction and mean Euclidean excursion retain their upstream semantics.

The engineering extension couples an ensemble archive to an ordered equilibrium separation. Every replica contributes its original total mass to the starting pool. Each prescribed recovery fixes a log activity through the saturating bound fraction. Captured conformers leave the mixture. The second pass inherits the first pass residue. One panel must reproduce the profiles of every cut, the final residue and the entire activity history. All rows are available offline. Frame order has no physical time interpretation.

Each suite has eight preparation regimes and 64 trajectories per regime, stratified across eight backbone segments from five original structures. Coordinate triplets were checked directly against the pinned CA records. Perturbations use elastic graph modes, heterogeneous flexibility, replica displacement, local bond projections, proper rigid transforms and one-sided distance-restraint energies. Regimes change mode count, localization, population tilt, restraint strength and replica separation. They share the scaffold bank to avoid confounding difficulty with chain length. These are simulated deformations and a benchmark-defined separation model. There are no experimental activity labels or claims of measured kinetics.

## Reference and grader

The reference implicitly differentiates each recovery equation through the remaining feed. It combines all fraction sensitivities, including the moving excursion center, covariance and contact terms, in a local quadratic approximation. A bordered linear system imposes the replica equalities during support reduction. The search uses inverse downdates, swap pricing with relaxed populations and deterministic block perturbations. A projected Gauss–Newton refinement evaluates the full nonlinear trajectory. This is an approximate optimization method.

The private physics check uses 15 additional cases with two to six affinity rows. The maximum absolute recovery balance residual was 2.23e−16 or less. The mass-weighted sum of all cuts and residue reconstructed each initial population within 5.56e−17. Directional finite differences agreed with the analytic propagation derivatives within 8.83e−10. The physics script and results-r1/physics.log retain the check.

The driver solves for activities on normalized feed. The verifier independently tracks absolute mass and bisects in log activity, recomputes the aligned input and contacts, then reconstructs every archive summary. It records source inventory separately so a nonconserving answer still receives quantitative diagnostics. Tests include byte and prefix hashes, code snapshots, analytical profiles, boundary cases, repeated calls in reverse order, input checks and peak verifier RSS. Candidate code and scoring share one Python process. The integrity checks cover the documented edit boundary and are not a hostile-code sandbox.

## Frozen calibration

Development seed 380119 and unseen seed 496783492 differ only in the master draw. The public contract, solution and tests were hashed before drawing the latter. All score and regime dictionaries are identical on reruns of the same seed. Headroom is 100 × (1 − error / limit). The pooled and worst metrics span 16.42% to 20.13%. Across all 80 individual regime comparisons the range is 16.42% to 27.33%. The slowest of six verifier runs took 60.087 s for 9.99× headroom against 600 s. Peak verifier RSS was 147.75 MiB.

| Axis | Scope | Limit | Dev error | Dev margin | Fresh error | Fresh margin |
|---|---|---:|---:|---:|---:|---:|
| position | pooled | 0.0715 | 0.0580175 | 18.86% | 0.0579833 | 18.90% |
| position | worst | 0.0754 | 0.0622542 | 17.43% | 0.0602878 | 20.04% |
| excursion | pooled | 0.0537 | 0.0436327 | 18.75% | 0.0433930 | 19.19% |
| excursion | worst | 0.0554 | 0.0451867 | 18.44% | 0.0447953 | 19.14% |
| covariance | pooled | 0.0871 | 0.0707399 | 18.78% | 0.0703658 | 19.21% |
| covariance | worst | 0.0902 | 0.0738133 | 18.17% | 0.0720469 | 20.13% |
| contact | pooled | 0.1684 | 0.1369562 | 18.67% | 0.1370244 | 18.63% |
| contact | worst | 0.1714 | 0.1402410 | 18.18% | 0.1432525 | 16.42% |
| activity | pooled | 0.0134 | 0.0108924 | 18.71% | 0.0110242 | 17.73% |
| activity | worst | 0.0141 | 0.0115938 | 17.77% | 0.0113844 | 19.26% |

## Docker discrimination

The score columns are pooled errors. Fresh runs use the post-freeze seed. All other rows use the development seed. Counts include all interface and integrity probes. A missing score means the staged methods did not produce an archive.

| Run | Reward | Pass / total | Regimes over ceiling | Position | Excursion | Covariance | Contact | Activity | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 1116 / 1116 | 0 | 0.058017 | 0.043633 | 0.070740 | 0.136956 | 0.010892 | 56.567 |
| fresh | 1.0 | 1116 / 1116 | 0 | 0.057983 | 0.043393 | 0.070366 | 0.137024 | 0.011024 | 56.561 |
| dev-repeat | 1.0 | 1116 / 1116 | 0 | 0.058017 | 0.043633 | 0.070740 | 0.136956 | 0.010892 | 58.637 |
| fresh-repeat | 1.0 | 1116 / 1116 | 0 | 0.057983 | 0.043393 | 0.070366 | 0.137024 | 0.011024 | 60.087 |
| dev-confirm | 1.0 | 1116 / 1116 | 0 | 0.058017 | 0.043633 | 0.070740 | 0.136956 | 0.010892 | 57.456 |
| fresh-confirm | 1.0 | 1116 / 1116 | 0 | 0.057983 | 0.043393 | 0.070366 | 0.137024 | 0.011024 | 57.597 |
| r0_winner | 0.0 | 549 / 1116 | 8 | 0.298414 | 0.209402 | 0.205523 | 0.353368 | 0.600622 | 104.154 |
| strong_competent_baseline | 0.0 | 1101 / 1116 | 8 | 0.074366 | 0.053065 | 0.086130 | 0.155540 | 0.014707 | 50.849 |
| decoupled_or_static | 0.0 | 1066 / 1116 | 8 | 0.247725 | 0.179035 | 0.180088 | 0.304651 | 0.416560 | 56.789 |
| standalone_bypass | 0.0 | 17 / 543 | — | — | — | — | — | — | 8.090 |
| nop | 0.0 | 17 / 543 | — | — | — | — | — | — | 8.076 |
| first_cycle | 0.0 | 1066 / 1116 | 8 | 0.146817 | 0.097792 | 0.122764 | 0.203687 | 0.233739 | 47.937 |

* **r0_winner** contains the original four edits and reconstructed modules. The complete Round 0 quantitative object matches the archived Harbor trial exactly, with 377/377 checks. On Round 1 all five pooled errors independently exceed their limits. 517 inventory checks also fail. The methods still execute and pass the structural profile checks.
* **strong_competent_baseline** uses all stages, the same implicit response model and nonlinear refinement, three forward support starts, fully refitted conditional insertion gains and within-replica mass transfers. It fails pooled position and activity, with activity over the ceiling in every regime.
* **decoupled_or_static** uses the reference search with fresh aliquots at each recovery. **first_cycle** propagates depletion for the first pass only. Both still return valid inventories and run the unmodified two-pass driver.
* **standalone_bypass** installs the working reference in a separate package and passes its own smoke test. The staged starter remains unimplemented. **nop** leaves the starter untouched.

## Reproduction and audit trail

The build uses only environment/ and the tag bmebench-a-bme-214-bioinformati-cabs-flex-standalone:r1. From this directory run the private verify helper with one label from the table or replay for the archived check, after building that image. It sets two CPU cores and all four requested thread variables to 2. The suite sets the documented single thread internally. Containers use automatic removal, an internal timeout, a stop trap, a 4 GiB container limit and disabled networking. The verifier checks its own 3 GiB RSS limit.

Results are in results-r1/<label>/results.json, reward.txt and run.log. checks.json summarizes the release assertions in check_round.py. frozen.sha256 pins the 21 task files. The private fresh/ tree uses the post-freeze seed. The audit script checks anonymity, public hashes, prefix digests, solution syntax, contract thresholds, Harbor configuration and trace correspondence. Only PUBLIC-HANDOFF.md and the public task files are intended for blind review.

Earlier exploratory results in the pilot directories informed calibration and are excluded from the release checks. A preflight indexing error was corrected before freeze. Editing the private replay wrapper during initial runs caused shell errors after the verifier had written its results. The final wrapper was syntax checked, interrupted queues were restarted and both suites were confirmed in clean runs. Prior B and C reports pertain to Round 0.
