# Role A verification, Round 2

**Ready for independent Role B review.** All four oracle runs passed 59/59 checks. Across 25 continuous limits per suite, measured headroom was 16.983% to 23.050% using 100 × (1 − score/limit). The slowest oracle had 9.05× time headroom. Resource and consistency checks are binary gates. No numerical errors are clipped for scoring.

## Replaying the previous winner

The archived trial is `synth/harbor-jobs/bme-sol-bme-214-bioinformati-cab-r1-a1-1798629766/bme-214-bioinformati-cabs-flex-s__oqcRNzn`. The three exact edit commands are preserved in `a-controls/r1_winner/` along with both resulting modules. `check_round.py` verifies those commands against the original trajectory and rebuilds the modules from the archived starter without the trailing smoke commands. Both modules agree byte for byte. Docker replay against the archived suite passed 83/83 with reward 1.0 and reproduced every reported metric from the solver trial. The same two modules pass the new smoke test and all structural and interface checks. In the new graded assay the winner receives 0.0 on quantitative error.

The solver used derivatives of fixed-conformation serial depletion to select a shared panel, then fit positive weights across the entire nonlinear untreated protocol. Its two-argument fractions call remains available. The driver evaluates its actual panel through the same tagged assay as every other submission. No task-specific adapter, source recognition or alternate scoring is involved.

## Physical changes and grounding

The upstream weighted alignment, strict nonlocal contacts, medoid frame extraction and trajectory analysis stay in the execution path. `PROVENANCE.md` lists the checkout, extraction lines and CA sources. The audit verified five coordinate traces against the original atom records. A private generator deforms those structures with collective modes and local bond correction. Four regimes stress core protection, overlapping basins, inventory skew and mobile termini over eight segment and restraint configurations. Each regime contains 128 trajectories.

An irreversible pulse transfers free molecules into a channel with modified affinity. A single mass balance fixes the activity for competing channels. The collected fraction is permanently removed. Between captures, a reversible transition over contact patterns redistributes survivors while preserving the tag. The archive induces its own transition matrix through its observed frames and initial populations. Both conditional structures are scored at every collection and after the final dwell. The five axes measure position, mean excursion, central covariance, contact map and joint log activity and tagged yield. This controlled assay extends the upstream analysis and makes no claims of measured dynamics.

The oracle propagates sensitivities through pulse transfer, implicit activity, depletion, transition probabilities and conditional normalization. It builds a local quadratic form from all five responses, preserves replica masses in constrained elimination and exchange, and refines panel populations on the full protocol. The fixed frame budget and positive, metered inventories apply at once to the two channels. No hidden seed, geometry table or test identifier is read by the solution.

## Validation design

The verifier stages the five contract modules, checks fixed bytes and prefixes, traces upstream calls and reconstructs the archive independently. Its reference uses pairwise city-block distances on the binary maps and an explicit stochastic matrix. Direct profile, boundary, immutability and repeated-call checks are separate from the 512 scored trajectories. The only smoke fixture in the image is a six-frame interface check.

The first holdout (966773198) passed but had two margins outside the requested range, 24.118% for position and 14.948% for contact. It became calibration data. Its complete logs are under `calibration-r2/`. The regime limits changed from 0.0542 to 0.05385 and from 0.1358 to 0.1369 respectively. Pooled limits, model, oracle and generator remained fixed. The final 22 files were hashed before drawing seed 4146777032. The new suite differs only in the seed. The development seed is 2843571. `results-r2/frozen.sha256` and `results-r2/checks.json` give the file and output digests. Duplicate runs compare the concatenated raw output bytes for all scored cases via SHA-256 in addition to comparing all numerical metrics.

| Run | Reward | Checks passed | Seconds | Peak RSS MiB | Time ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev | 1.0 | 59/59 | 66.317 | 194.55 | 9.05× |
| fresh | 1.0 | 59/59 | 63.334 | 193.79 | 9.47× |
| dev-repeat | 1.0 | 59/59 | 61.171 | 194.57 | 9.81× |
| fresh-repeat | 1.0 | 59/59 | 60.167 | 194.38 | 9.97× |
| r1_winner | 0.0 | 36/59 | 159.807 | 162.97 | 3.75× |
| strong_competent_baseline | 0.0 | 34/59 | 61.233 | 194.39 | 9.80× |
| decoupled_or_static | 0.0 | 34/59 | 62.931 | 194.57 | 9.53× |
| standalone_bypass | 0.0 | 8/59 | 7.133 | 162.45 | 84.12× |
| nop | 0.0 | 8/59 | 7.420 | 162.45 | 80.86× |
| tangent_only | 0.0 | 54/59 | 53.175 | 171.97 | 11.28× |

## Scores and headroom

| Scope | Position | Excursion | Covariance | Contact | Process |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled ceiling | 0.0533000 | 0.0400000 | 0.0666000 | 0.1339000 | 0.0011120 |
| Each regime ceiling | 0.0538500 | 0.0408000 | 0.0679000 | 0.1369000 | 0.0011300 |
| dev core | 0.0416877 (22.59%) | 0.0318367 (21.97%) | 0.0527974 (22.24%) | 0.1084201 (20.80%) | 0.0009046 (19.95%) |
| dev overlap | 0.0435641 (19.10%) | 0.0330616 (18.97%) | 0.0563672 (16.98%) | 0.1063740 (22.30%) | 0.0009217 (18.44%) |
| dev skew | 0.0431094 (19.95%) | 0.0319845 (21.61%) | 0.0522488 (23.05%) | 0.1079924 (21.12%) | 0.0008934 (20.93%) |
| dev termini | 0.0441981 (17.92%) | 0.0330213 (19.07%) | 0.0546908 (19.45%) | 0.1124047 (17.89%) | 0.0008973 (20.60%) |
| dev pooled | 0.0431497 (19.04%) | 0.0324810 (18.80%) | 0.0540506 (18.84%) | 0.1088204 (18.73%) | 0.0009043 (18.68%) |
| fresh core | 0.0429285 (20.28%) | 0.0317845 (22.10%) | 0.0526297 (22.49%) | 0.1089108 (20.45%) | 0.0008855 (21.64%) |
| fresh overlap | 0.0435150 (19.19%) | 0.0327238 (19.79%) | 0.0563299 (17.04%) | 0.1065367 (22.18%) | 0.0009276 (17.91%) |
| fresh skew | 0.0433650 (19.47%) | 0.0323372 (20.74%) | 0.0527799 (22.27%) | 0.1078551 (21.22%) | 0.0008998 (20.37%) |
| fresh termini | 0.0447048 (16.98%) | 0.0330165 (19.08%) | 0.0542757 (20.07%) | 0.1124946 (17.83%) | 0.0009119 (19.30%) |
| fresh pooled | 0.0436333 (18.14%) | 0.0324688 (18.83%) | 0.0540243 (18.88%) | 0.1089718 (18.62%) | 0.0009063 (18.50%) |

## Controls

The score table below includes only controls with fully reconstructed panels. The count gives regimes with at least one exceeded ceiling. All controls ran against the development suite.

| Control | Position | Excursion | Covariance | Contact | Process | Failed regimes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r1_winner | 0.0619767 | 0.0470004 | 0.0745913 | 0.1388060 | 0.0744025 | 4/4 |
| strong_competent_baseline | 0.0717928 | 0.0504974 | 0.0830187 | 0.1455792 | 0.0023881 | 4/4 |
| decoupled_or_static | 0.0641029 | 0.0483602 | 0.0755225 | 0.1435820 | 0.0707763 | 4/4 |
| tangent_only | 0.0431512 | 0.0325119 | 0.0540110 | 0.1088274 | 0.0035995 | 4/4 |

* The competent baseline uses all five channel-aware derivatives, three starts, replica-constrained forward admission with refitting, within-replica swaps and nonlinear refinement. It passes every interface and reconstruction check.
* The static control keeps the pulse, competing capture, two passes and panel optimization but assumes no conformational relaxation when selecting the archive.
* The tangent-only control uses the complete joint model including exchange, retaining the solution of the local quadratic problem without nonlinear refitting.
* The standalone implementation installs the working solution in a separate package and passes its own smoke test. The staged submission still lacks the requested methods. The no-op leaves the original starter untouched.

## Audit and reproduction

The private `physics` runner checks absolute mass, irreversible tag accounting, detailed balance and agreement with finite differences on 15 additional cases. The largest absolute mass discrepancy was below 1e−12, and all three derivative discrepancies were below 1e−8. See `results-r2/physics.log`.

The image was built only from environment/ with the requested Round 2 tag on ARM64. Each manual run used automatic removal, two CPUs, the four thread variables set to two, disabled networking and a 4 GiB container memory limit. The internal test script sets numerical libraries to one thread as disclosed. The runner traps termination and stops only its own named container. Each run has a log, results.json and reward.txt under `results-r2/`. The role handoff excludes all private code, trials, validation data and reports.

For reproduction build the image with the same tag, run `./verify replay`, `./physics`, then `./verify NAME` for each run in the timing table. Run `python3 audit.py` and `python3 -B check_round.py`. The historical B and C reports apply to Round 1. Round 2 awaits independent verification.
