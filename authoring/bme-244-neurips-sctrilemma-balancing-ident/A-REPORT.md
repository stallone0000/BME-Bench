# Role A · Round 2 · Single-cell recovery from overlapping lysate pools

## Result and scope

The archived winner reproduced the original 120 scores exactly, then missed all 25 release ceilings. Its Round 2 run completed every scored call, the boundary case and repeat within the budgets. Its pooled identity error rose from 0.0980 on the archive to 0.4447. Each count row now represents two cells, so fitting one lineage and one expression state to that row assigns the other source's signal to the wrong cell.

The intervention remains one method in the same frozen CPU PanelVAE. The public panel package including the prefix, signature, trained weights and reference arrays is byte-identical to the Round 1 archive. The single public smoke check is unchanged. The native encoder and decoder retain multiplicative expression gating, cross-attention and pooled-query modulation. This follows the shared representation and decoder tests in the upstream Figure 4 intervention code at commit `cf906e7ee3b721e850d87ef2bec154324b526993`. The indexed lysate experiment and its scoring are synthetic benchmark extensions. No patient data or clinical claims are involved.

## Assay and constraints

Each regime contains 18 independent cohorts of 576 cells in 24 sublibraries. Each source sends its RNA to two wells in a cyclic group of three. The split conserves yield. Relative yields vary with lineage, activity and individual effects. Opposing replicate lanes share a hidden orientation for each condition, with block pressure variation and individual split noise. Orientation can reverse between conditions. Ambient RNA enters after pooling. The block controls omit crossed bead and preservation effects with local specimen deviations. Each well has separate exposure, probe failures, overdispersion and detection loss. Control depths and well budgets reflect the pooled assay. All effects coexist in all four regimes.

The verifier evaluates one clean composition and one intervention per source. The simplex, token mean, RMS and CPU and memory constraints apply on every call. The same adjusted memory drives anchor similarity, within-lineage and within-triplet variation, primary and weak-source displacement by processing stratum, expression recovery and paired donor-lineage contrasts. Pooling sources together loses private state. Overcorrecting a weak contributor changes both its lineage representation and the donor contrast. Preserving the token mean restricts decoder refinement to a subspace. Both per-regime and pooled ceilings bind independently. No causal ordering is imposed.

## Implementations and calibration

The oracle fits signed technical profiles, compares cartridge orientations using joint triple likelihoods, and fits source activities, relative yields, exposure and capture amplitudes jointly. It alternates local and cohort parameter updates, revisits competing lineage calls in both incident wells, then refines the frozen memory on the zero-mean subspace. It uses only the method arguments and frozen model.

* `r1_winner` is the archived starter with the trial's literal edits from steps 11, 21, 27, 40, 42 and 50. See `r2/recover.py`, `r2/replay.py` and `a-controls/r1_winner/replay.json`. The SHA-256 in both run logs is `e4a09000f5ec179ed4b597c700b1abee4ae0d40233f586904c45850baf4dfe9c`.
* `strong_competent_baseline` scores all 216 triple assignments, estimates relative yields and continuous block pressure from a neutral start, fits technical profiles and biological state, reassigns sources, and performs the same decoder refinement. It learns each block's pressure independently. Single-well fits have equivalent support under the two orientations. Sharing evidence across paired lanes changes the result.
* `decoupled_or_static` fits triple identities and state with equal aliquots throughout, including the local capture fit and token refinement.
* `standalone_bypass` takes the entire oracle fraction estimator and returns zero token adjustment. This isolates the frozen decoder requirement.
* `nop` retains the unmodified starter.

The earlier pilot with smaller continuous pressure shifts gave weak separation for equal aliquots. The release uses paired opposing lanes. Pilot exposure overflow motivated bounded robust updates. A development freeze with twelve cohorts per regime passed its independent draw but had 28.13% headroom on Ambient identity. We retired that freeze and increased to three complete abundance rotations per regime. Two development runs calibrated the expanded design. Early expanded timings under host contention reached 147.75 s. The release sets passive OpenMP waiting and retains two threads. Timings can vary with host load. No validation seed was used in the oracle. The private pilot logs are retained separately from the release evidence.

The independent literal metric check in `r2/check_metrics.py` exercised all four regimes, including a forced equal share, and reproduced every metric to a maximum absolute difference below 4e-17. It checks triplet incidence, eligible contrasts and invalid simplex, token mean, token norm and dtype cases. The public file scan and Harbor task parse cover all 14 task files including the 11-file handoff.

## Frozen evaluation

The release snapshot is `r2/v2/manifest.sha256`. The task was frozen before generating validation seed `32778361077256863`. Development uses `932880117`. Only the seed line in a temporary verifier copy changes for validation. The release runs use the ARM64 Docker image `bmebench-a-bme-244-neurips-sctrilemma-balancing-ident:r2` with network disabled, 4 GiB memory, two CPUs and all four thread counts set to two. OpenMP waiting is passive. Wall time covers the complete test shell including interpreter startup and scoring. RSS is the Python process high water mark.

Both pairs of runs have exactly identical within-seed cohort scores. Each run also repeats the first scored call and checks both returned arrays. The reference has no access to the regime, seed or truth. Each score is compared in full precision. Headroom below is 100 × (1 − score/ceiling). Runtime margin uses 560 seconds.

| Run | Reward | Passed | Wall (s) | Margin | RSS (MiB) |
| --- | --- | --- | --- | --- | --- |
| dev | 1.0 | 112/112 | 85.029 | 6.59× | 772.89 |
| dev2 | 1.0 | 112/112 | 104.888 | 5.34× | 768.68 |
| fresh | 1.0 | 112/112 | 97.179 | 5.76× | 769.07 |
| fresh2 | 1.0 | 112/112 | 105.768 | 5.29× | 753.64 |

### Ceilings

| Average | Identity | State | Context | Expression | Contrast |
| --- | --- | --- | --- | --- | --- |
| Pooled | 0.185000 | 0.081500 | 0.031300 | 0.312000 | 0.192000 |
| Drift | 0.166000 | 0.073000 | 0.028000 | 0.305000 | 0.183000 |
| Ambient | 0.212000 | 0.093000 | 0.035600 | 0.324000 | 0.210000 |
| Prevalence | 0.199000 | 0.087500 | 0.033500 | 0.319000 | 0.204000 |
| Dropout | 0.176000 | 0.078000 | 0.030000 | 0.314000 | 0.190000 |

### Dev scores and headroom

| Average | Identity | State | Context | Expression | Contrast |
| --- | --- | --- | --- | --- | --- |
| Drift | 0.133001 | 0.058050 | 0.022242 | 0.245804 | 0.146113 |
| Ambient | 0.172494 | 0.074778 | 0.028676 | 0.262803 | 0.167613 |
| Prevalence | 0.164989 | 0.071472 | 0.026869 | 0.258415 | 0.164979 |
| Dropout | 0.141183 | 0.062532 | 0.024269 | 0.252138 | 0.150905 |
| Pooled | 0.152917 | 0.066708 | 0.025514 | 0.254790 | 0.157403 |

| Average | Identity | State | Context | Expression | Contrast |
| --- | --- | --- | --- | --- | --- |
| Drift | 19.88% | 20.48% | 20.56% | 19.41% | 20.16% |
| Ambient | 18.63% | 19.59% | 19.45% | 18.89% | 20.18% |
| Prevalence | 17.09% | 18.32% | 19.79% | 18.99% | 19.13% |
| Dropout | 19.78% | 19.83% | 19.10% | 19.70% | 20.58% |
| Pooled | 17.34% | 18.15% | 18.49% | 18.34% | 18.02% |

### Fresh scores and headroom

| Average | Identity | State | Context | Expression | Contrast |
| --- | --- | --- | --- | --- | --- |
| Drift | 0.132278 | 0.058432 | 0.021778 | 0.242572 | 0.142322 |
| Ambient | 0.167603 | 0.073551 | 0.027939 | 0.260377 | 0.168590 |
| Prevalence | 0.161410 | 0.070437 | 0.027265 | 0.260908 | 0.162138 |
| Dropout | 0.136258 | 0.061361 | 0.023916 | 0.253216 | 0.149940 |
| Pooled | 0.149387 | 0.065945 | 0.025224 | 0.254268 | 0.155747 |

| Average | Identity | State | Context | Expression | Contrast |
| --- | --- | --- | --- | --- | --- |
| Drift | 20.31% | 19.96% | 22.22% | 20.47% | 22.23% |
| Ambient | 20.94% | 20.91% | 21.52% | 19.64% | 19.72% |
| Prevalence | 18.89% | 19.50% | 18.61% | 18.21% | 20.52% |
| Dropout | 22.58% | 21.33% | 20.28% | 19.36% | 21.08% |
| Pooled | 19.25% | 19.09% | 19.41% | 18.50% | 18.88% |

## Negative controls

| Control | Reward | Wall (s) | RSS (MiB) | Pooled | Drift | Ambient | Prevalence | Dropout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1_winner | 0.0 | 218.563 | 950.27 | 5 | 5 | 5 | 5 | 5 |
| strong_competent_baseline | 0.0 | 99.345 | 769.65 | 3 | 3 | 3 | 2 | 3 |
| decoupled_or_static | 0.0 | 96.52 | 758.9 | 4 | 5 | 4 | 4 | 4 |
| standalone_bypass | 0.0 | 47.901 | 741.28 | 1 | 1 | 1 | 1 | 1 |
| nop | 0.0 | 3.142 | 510.9 | — | — | — | — | — |

The last five columns count failed ceilings out of five. Every scored control cleared the boundary, integrity, validity, deterministic repeat and resource checks. The unmodified starter reaches its unimplemented method at the boundary.

### r1_winner

| Average | Identity | State | Context | Expression | Contrast |
| --- | --- | --- | --- | --- | --- |
| Drift | 0.439298 | 0.179638 | 0.070479 | 0.388788 | 0.353532 |
| Ambient | 0.450954 | 0.182347 | 0.080580 | 0.392076 | 0.353625 |
| Prevalence | 0.446834 | 0.180189 | 0.075636 | 0.384603 | 0.346543 |
| Dropout | 0.441699 | 0.179208 | 0.075328 | 0.385367 | 0.326444 |
| Pooled | 0.444696 | 0.180345 | 0.075506 | 0.387709 | 0.345036 |

### strong_competent_baseline

| Average | Identity | State | Context | Expression | Contrast |
| --- | --- | --- | --- | --- | --- |
| Drift | 0.195166 | 0.084530 | 0.029033 | 0.276972 | 0.179054 |
| Ambient | 0.231545 | 0.098969 | 0.036439 | 0.292578 | 0.197092 |
| Prevalence | 0.211518 | 0.091140 | 0.032268 | 0.283269 | 0.187213 |
| Dropout | 0.198249 | 0.086283 | 0.030705 | 0.280341 | 0.179841 |
| Pooled | 0.209120 | 0.090230 | 0.032111 | 0.283290 | 0.185800 |

### decoupled_or_static

| Average | Identity | State | Context | Expression | Contrast |
| --- | --- | --- | --- | --- | --- |
| Drift | 0.240583 | 0.102654 | 0.039280 | 0.305007 | 0.205865 |
| Ambient | 0.258364 | 0.109943 | 0.043081 | 0.311686 | 0.217542 |
| Prevalence | 0.249809 | 0.106257 | 0.041318 | 0.307427 | 0.212764 |
| Dropout | 0.238704 | 0.102380 | 0.040685 | 0.305591 | 0.206403 |
| Pooled | 0.246865 | 0.105309 | 0.041091 | 0.307428 | 0.210644 |

### standalone_bypass

| Average | Identity | State | Context | Expression | Contrast |
| --- | --- | --- | --- | --- | --- |
| Drift | 0.133001 | 0.058050 | 0.022242 | 0.348354 | 0.147170 |
| Ambient | 0.172494 | 0.074778 | 0.028676 | 0.368017 | 0.168368 |
| Prevalence | 0.164989 | 0.071472 | 0.026869 | 0.361831 | 0.165634 |
| Dropout | 0.141183 | 0.062532 | 0.024269 | 0.353737 | 0.151745 |
| Pooled | 0.152917 | 0.066708 | 0.025514 | 0.357985 | 0.158229 |

## Reproduction

`run-r2.sh` takes a control name or `oracle`, an unused evidence suffix and an optional seed. For example, from the private task directory run `./run-r2.sh oracle recheck 32778361077256863` after building the tagged image from the task's environment directory. The archived replay uses the archived image contents under the same tag, built first. Each container has automatic removal and a cleanup trap. Raw release logs, JSON and reward files live under `r2/<control>-v2/` and `r2/oracle-v2-<run>/`. The separate archived replay is under `r2/r1_winner-archived/`. Run `python3 r2/attest.py v2` to verify the release evidence against the frozen task, including the public table.

The manual Docker results are Role A evidence. Role B should independently verify the public contract and generator, then run its own evaluation. Historical B and C reports refer to Round 1. The source mapping and redistribution caveat remain in `PROVENANCE.md`.
