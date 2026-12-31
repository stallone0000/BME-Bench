# Role A engineering report, Round 1

The original winning patch reproduced its six recorded scores exactly to the logged precision. It scored 1.0 on the archived task and 0.0 on the final streaming task. The upgraded Gaussian baseline missed five of six metrics in every regime. The oracle met all 30 continuous limits in both corpora and reproduced every case on a second run.

## System and upstream boundary

The commit checked locally was 8fcefeda3d5021148376ac82599f6219a6f5f732. See PROVENANCE.md for the source map and UPSTREAM-LICENSE.txt for the distribution terms. The fixed spatial and encoder prefixes, attention layers, configuration and views are unchanged. The calibrated PairwiseLegendreBias generates both the original and moving fields. The frozen hybrid EEGEncoder uses the Legendre anchors and pair bias. The verifier runs encode_teacher_targets and compute_logspec_view on assembled two-second signals. The phantom, front end and fault dynamics are benchmark extensions. This is synthetic instrument validation with a deterministic small probe. It makes no clinical or pretrained-model accuracy claim.

Each gate exposes a single 50 ms packet. The simulator yields copies, the verifier snapshots all three outputs and only then does the generator advance. There is zero lookahead across packets. Within a packet the full burst is available. The electrode baseline integrates motion, contact, ocular and neural voltage at every tick, even without readout. A renewed contact resets the clock draw. Gain changes, cap rotation and partial montage overlap complicate both the subsequent measurements and their interpretation. Outputs stay in the nominal neural field space under a hard subspace check. The verifier checks input and weight immutability, fixed bytes, repeated streams and resource limits. Candidate and reference modules run in the same Python process under the contract's restrictions on introspection.

The four populations stress cap motion with short bursts, frontal slow rhythms with high ocular load, sparse rewiring with absent sites, and strong cable traction. A preliminary 64-recording mobile group gave timing margins up to 25.56% after initial calibration. We doubled that population, retained its first 64 dev recordings, and revised the affected limits before a new holdout draw. The other groups each have 64 recordings. Pooled scores weight all 320 recordings equally. Each suite therefore commits 12,800 scored packets plus 160 replay packets. Earlier pilot evidence stays in logs/r1. Final evidence lives in logs/r1-final.

## Oracle

The continuous state carries both oscillator quadratures, two motion gains and one baseline per physical electrode. Within a packet the solver constructs Gaussian observation and endpoint maps. It marginalizes filtered colored fault voltage jointly with the missing offset, including the cross-covariance with the final baseline. It passes the discrete joint law and moment-matched continuous state across packets. The latter approximation loses some discrete-continuous dependence. The 32 centered draws approximate each packet's posterior and need no future observations. A separate dense lag-covariance calculation in a-controls/physics_check.py agreed within 4e-10 on first-packet joint probabilities and 3e-16 on the next discrete prediction in four independent checks.

## Frozen Docker results

The final verifier uses dev base 720328 and validation base 1713508148. Only the seed differs. The final contract, verifier and solution hashes are recorded in frozen.sha256. Each suite ran twice in clean containers with the same per-case results, full precision pooled scores and 44/44 checks passed. Time includes the verifier shell and interpreter startup, measured in whole seconds. The timeout is 600 s. Headroom is 100 × (1 − score / ceiling).

| Run | Reward | Time (s) | Margin | Peak RSS (MiB) | Headroom range |
| --- | --- | --- | --- | --- | --- |
| dev-oracle | 1.0 | 41 | 14.63× | 560.75 | 15.938–21.654% |
| dev-repeat-oracle | 1.0 | 39 | 15.38× | 560.6 | 15.938–21.654% |
| fresh-r1-oracle | 1.0 | 54 | 11.11× | 558.2 | 15.113–23.305% |
| fresh-repeat-oracle | 1.0 | 42 | 14.29× | 560.15 | 15.113–23.305% |

### Scores and headroom

Each cell gives score and percentage headroom.

| Corpus | Population | voltage | latent | relation | power | clock | contact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev-oracle | mobile | 0.409318 (20.52%) | 0.268554 (20.31%) | 0.154580 (19.07%) | 0.703920 (20.19%) | 0.360627 (15.94%) | 0.557051 (20.87%) |
| dev-oracle | frontal | 0.517272 (20.30%) | 0.332973 (19.77%) | 0.160644 (20.08%) | 0.801733 (20.07%) | 0.398070 (19.91%) | 0.618348 (18.96%) |
| dev-oracle | sparse | 0.449251 (19.63%) | 0.298604 (19.51%) | 0.174802 (21.26%) | 0.742882 (20.03%) | 0.357256 (21.65%) | 0.499775 (20.42%) |
| dev-oracle | traction | 0.415855 (21.39%) | 0.269755 (21.35%) | 0.156125 (18.68%) | 0.720182 (19.98%) | 0.311085 (20.64%) | 0.594320 (19.36%) |
| dev-oracle | pooled | 0.440203 (18.33%) | 0.287688 (18.73%) | 0.160146 (17.87%) | 0.734527 (18.20%) | 0.358600 (18.50%) | 0.566738 (17.98%) |
| fresh-r1-oracle | mobile | 0.402260 (21.89%) | 0.261264 (22.47%) | 0.152516 (20.15%) | 0.703415 (20.25%) | 0.340010 (20.74%) | 0.557271 (20.84%) |
| fresh-r1-oracle | frontal | 0.501878 (22.67%) | 0.330404 (20.39%) | 0.162839 (18.98%) | 0.814972 (18.75%) | 0.419369 (15.62%) | 0.633273 (17.00%) |
| fresh-r1-oracle | sparse | 0.450601 (19.39%) | 0.303086 (18.31%) | 0.170263 (23.30%) | 0.728777 (21.55%) | 0.366920 (19.54%) | 0.504283 (19.70%) |
| fresh-r1-oracle | traction | 0.424130 (19.82%) | 0.271086 (20.97%) | 0.153371 (20.12%) | 0.709474 (21.17%) | 0.332755 (15.11%) | 0.606278 (17.74%) |
| fresh-r1-oracle | pooled | 0.436226 (19.07%) | 0.285421 (19.37%) | 0.158301 (18.82%) | 0.732011 (18.48%) | 0.361231 (17.90%) | 0.573412 (17.02%) |

## Adversarial controls

The winner is the unadapted workspace patch extracted from trajectory steps 9, 10, 25, 26 and 32. See a-controls/r0_winner. The archived replay uses the original 120 recordings. On the new interface its gate likelihoods still run, but its backward scans have no future packets, and its observation law omits the moving field, motion pickup and electrode memory.

The strong control shares the full gate likelihood, filtered fault response, posterior sampling and discrete transition with the oracle. It propagates the continuous design covariance through the actual history of settings while treating each packet as a new estimation problem. It avoids feeding previous continuous voltage estimates into the next inverse. The static control uses the nominal prior covariance, mean burst start and spatial minimum mean-square estimator. Both produce valid ensembles. The standalone polynomial and static estimator is installed as predict.py outside the prescribed extension API. Like the untouched starter, it fails at the missing spatial extension. The three integrated negative controls completed all 320 recordings and passed every hard check.

| Control | Reward | Seconds | Misses by regime in contract order | Pooled misses |
| --- | --- | --- | --- | --- |
| r0_winner | 0.0 | 107 | 6, 6, 6, 6 | 6 |
| strong_competent_baseline | 0.0 | 56 | 5, 5, 5, 5 | 5 |
| decoupled_or_static | 0.0 | 13 | 6, 6, 6, 6 | 6 |
| standalone_bypass | 0.0 | 2 | field gate | — |
| nop | 0.0 | 1 | field gate | — |

| Pooled result | voltage | latent | relation | power | clock | contact |
| --- | --- | --- | --- | --- | --- | --- |
| r0-recheck-r0_winner | 0.395770 | 0.279266 | 0.137324 | 0.554986 | 0.023227 | 0.108751 |
| dev-r0_winner | 1.062683 | 0.608553 | 0.395393 | 1.562769 | 0.814080 | 1.089885 |
| dev-strong_competent_baseline | 0.656607 | 0.420139 | 0.254625 | 1.120846 | 0.475982 | 0.623708 |
| dev-decoupled_or_static | 1.135308 | 0.731070 | 1.507910 | 2.083716 | 0.939858 | 0.803504 |

The archived diagnostics used log loss. Round 1 uses root Brier scores throughout. Compare each run to its own ceilings.

## Reproduction

Build the environment with tag bmebench-a-bme-208-neurips-spera-spherical-prior-eeg:r1. Use run-r1.sh with the control name or oracle, optionally followed by fresh-r1, fresh-repeat, dev-repeat or r0-recheck as appropriate. The runner uses automatic removal, two CPUs, all four library thread caps, offline networking, 3 GiB and an exit cleanup trap. Run check-physics.sh for the independent calculation and python3 check-evidence.py fresh-r1 for the cross-run audit. The public manifest is in PUBLIC-HANDOFF.md. The existing B and C reports document the archived round only.
