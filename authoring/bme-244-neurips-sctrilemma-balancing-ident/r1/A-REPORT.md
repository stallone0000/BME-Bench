# Role A • Round 1 verification

This revision keeps one offline intervention on the native pooled representation and full-token decoder. The public panel, checkpoint, model source and eight-cell smoke fixture match the archived version byte for byte. The upstream HEAD is `cf906e7ee3b721e850d87ef2bec154324b526993`. See `PROVENANCE.md` for the source mapping and redistribution caveat. The design follows the intervention experiment’s `encode_batch`, `decode_tokens`, `pooled` and `refine_all` paths. The expression gate, two cross-attention encoder blocks, four posterior tokens, mean pooling and modulated decoder queries operate on the same fitted network. An earlier routing check on these weights in `final/routing.log` found mean cell L1 decoder change of 0.482 when replacing the four tokens by their broadcast mean with zero change in pooling. The compact checkpoint, counts and scoring thresholds are synthetic. They carry no clinical performance claim.

## What changed

Round 0’s winning method used measured standards, empty controls, an exposure axis, lineage programs and donor effects, followed by constrained memory optimization. The new assay includes crossed, unlabeled bead and preservation states within sublibraries. Their log responses have a cohort profile, condition drift, specimen deviations shared between replicates, individual amplitude noise and an interaction. State prevalence depends on biology and handling. Neither calibration table samples these responses. The inference problem now requires separating those shifts from real responses of the same marker genes.

Each of four stress regimes contains six cohorts of six paired donors, two conditions, two technical replicates per condition and 36 cells per replicate. That gives 20,736 scored cells in 24 cohorts. Rotating nominal prevalence ranks across replicates of the experiment balances which lineage dominates. All four regimes draw independent technical profiles, donor effects, cells, biological responses, library noise, missing probes and excess zeros. Regimes emphasize condition drift, ambient RNA, biased group frequencies and dropout respectively. The verifier also makes a small boundary call and repeats the first scored call at the end.

The five gates protect angular similarity to anchors, within-lineage state, displacement within technical strata, decoded expression and paired within-lineage differential expression. Shrinkage can reduce technical displacement while losing rare lineages, within-lineage variation and contrasts. Errors of opposing processing states cannot cancel in a block average. Expression combines RMS Hellinger distance to clean cells with the fraction of the original decoder mismatch remaining against the submitted fractions. This explicitly measures the intervention while the other axes protect biology. The feasible set enforces unit composition, per-cell RMS at most 0.25 and feature-wise zero token mean within 1e-5. A separate pristine model performs scoring. Package checks and state digests cover ordinary integration failures within a common Python process. They provide no hostile-process isolation.

## Methods and records

The reference method clusters residual log ratios, alternates a zero-inflated count fit with block and processing response updates, shares specimen evidence between paired replicates, revisits technical and lineage assignments, and averages competing hypotheses. A second dominant-lineage initialization is available on poorly explained skewed samples. It adjusts decoder memory by projected optimization without changing the pooled representation. It receives only public inputs. The frozen panel is CPU-only here, within the compbio-gpu stack.

The winner in `a-controls/r0_winner/` comes from trajectory edit steps 11, 13, 21, 25 and 31. Replaying them on the archived starter gives SHA-256 `0cc53b530fa29e2aa08f111e8cd834b305c8add39f9c4516aa57b724d44a7c14`. The retained Docker replay in `r1/r0_winner-archived` earned 1.0 with exact equality to the original Harbor trial across all 12 regime vectors and the pool. The Round 1 trial installs that identical module without an adapter.

The strong control estimates four condition-specific groups, fits structural zeros, block gains and biological activity, averages lineage hypotheses and optimizes memory. It lacks local specimen response fitting and iterative technical reassignment. The static control inverts controls separately, subtracts ambient signal and smooths toward a nearby anchor. The standalone control uses the reference count estimator without model calls, returning its fractions and zero memory through the required entry point. This tests a working standalone estimator against every scoring gate. The nop control leaves the starter untouched.

The unfinished draft and pilot evidence are retained separately. Its eight-cohort gate check exceeded 28% on one contrast margin and its zero-memory ablation still passed. This release changes the reconstruction metric, balances lineage ranks, normalizes response magnitude per lineage, and uses 24 blocks per cohort to keep a substantial compute margin. Two calibration draws in `r1/release/oracle-cal{1,2}` used provisional thresholds and were used only for score calibration. Their outer shell summaries were interrupted by a harness edit after Docker produced the records. They are excluded from the proof. All results below use the final harness. Earlier Role B and C records apply to Round 0.

The first full suite used 396241 and a fresh validation seed of 384149147. Both passed twice. The strong estimator failed in three regimes but its dropout Context error of 0.03531 narrowly met 0.0356. I tightened the dropout Context ceiling to 0.0335 and reduced slack on dropout Identity, State and Contrast. No other limit, solver, control, metric or cohort changed. The initial image record, original limits and trial results are under `r1/release/first`. A second draw at 155775363 passed twice, but minimum margin was 11.02% in the high-ambient regime. I used that draw for calibration, allowing more error on drift Identity and State and ambient Identity, State and Context. I tightened the prevalence limits on Identity, State, Context and Contrast. Those intermediate trials are in `second`. The estimator, controls, cohorts, scoring formulas and pooled limits remained fixed throughout. The proof compares scored controls before and after calibration and rechecks the earlier draws against the shipped gates. Both prior validation draws now count as calibration and are excluded from the final validation table. Applying the eventual limits retrospectively to the first calibration validation draw gives 29.02% on the nonbinding ambient Context entry. The headroom ranges reported below describe the shipped draw and the independent post-freeze draw only.

## Docker results

The development runs (main and main2) use the shipped seed 396241. After recording all 14 task file digests and building the ARM64 image, `freeze.sh` drew 734847734 from system randomness for validation (blind and blind2). The runner substituted only that integer in a disposable verifier copy. Both draws were evaluated twice in clean containers. The entire per-cohort score record and all nonresource checks are identical within each pair of runs. No threshold or estimator changed after the draw. Reproducibility here refers to these runs on the specified image and architecture. It gives no guarantee over arbitrary future draws.

| Oracle | Reward | Checks | Wall seconds | 560 s / wall | Peak RSS MiB |
|---|---|---|---|---|---|
| main | 1.0 | 15/15 | 59.663 | 9.39× | 806.1 |
| main2 | 1.0 | 15/15 | 57.749 | 9.70× | 816.34 |
| blind | 1.0 | 15/15 | 71.847 | 7.79× | 806.09 |
| blind2 | 1.0 | 15/15 | 62.662 | 8.94× | 803.57 |

Wall time includes Python startup and scoring via `test.sh`. Each container ran with two CPUs, four thread caps of two, no network and a 4 GiB memory cap. The verifier also enforces a 3072 MiB peak RSS limit. The five pooled and twenty regime gates are all mandatory. Headroom equals 100 × (1 − score / ceiling). Binding entries are the pooled score and the minimum headroom among the four regimes for each axis. All other entries must also remain between 15% and 28%.

### Main

| Error | Identity | State | Context | Expression | Contrast |
|---|---|---|---|---|---|
| R01 | 0.131412 | 0.063553 | 0.024171 | 0.254462 | 0.144321 |
| R02 | 0.151604 | 0.072189 | 0.027941 | 0.269128 | 0.168779 |
| R03 | 0.151611 | 0.071418 | 0.027502 | 0.264637 | 0.163453 |
| R04 | 0.146724 | 0.069862 | 0.026867 | 0.260405 | 0.144283 |
| pooled | 0.145338 | 0.069255 | 0.026620 | 0.262158 | 0.155209 |

| Headroom | Identity | State | Context | Expression | Contrast |
|---|---|---|---|---|---|
| R01 | 26.99% | 25.23% | 26.31% | 21.70% | 24.04% |
| R02 | 23.82% | 23.20% | 24.07% | 19.66% | 17.67% |
| R03 | 18.92% | 18.84% | 19.11% | 20.29% | 17.86% |
| R04 | 23.98% | 22.38% | 19.80% | 22.03% | 24.85% |
| pooled | 20.58% | 20.40% | 20.54% | 19.34% | 19.58% |
| Tightest regime | 18.92% | 18.84% | 19.11% | 19.66% | 17.67% |

### Blind

| Error | Identity | State | Context | Expression | Contrast |
|---|---|---|---|---|---|
| R01 | 0.145890 | 0.069366 | 0.026344 | 0.261958 | 0.147197 |
| R02 | 0.152600 | 0.072090 | 0.027468 | 0.265687 | 0.159973 |
| R03 | 0.148711 | 0.069784 | 0.026172 | 0.264875 | 0.157515 |
| R04 | 0.159224 | 0.074069 | 0.027988 | 0.267941 | 0.158402 |
| pooled | 0.151607 | 0.071327 | 0.026993 | 0.265115 | 0.155772 |

| Headroom | Identity | State | Context | Expression | Contrast |
|---|---|---|---|---|---|
| R01 | 18.95% | 18.39% | 19.68% | 19.40% | 22.53% |
| R02 | 23.32% | 23.31% | 25.36% | 20.69% | 21.96% |
| R03 | 20.48% | 20.70% | 23.02% | 20.22% | 20.85% |
| R04 | 17.50% | 17.70% | 16.45% | 19.78% | 17.50% |
| pooled | 17.15% | 18.01% | 19.42% | 18.43% | 19.29% |
| Tightest regime | 17.50% | 17.70% | 16.45% | 19.40% | 17.50% |

### Controls on the shipped verifier

| Method | Reward | Failed regimes | Wall s | Identity | State | Context | Expression | Contrast |
|---|---|---|---|---|---|---|---|---|
| r0_winner | 0.0 | 4 | 214.68 | 0.327548 | 0.141627 | 0.094557 | 0.398759 | 0.402618 |
| strong_competent_baseline | 0.0 | 4 | 76.102 | 0.160668 | 0.080290 | 0.038132 | 0.281191 | 0.192732 |
| decoupled_or_static | 0.0 | 4 | 10.007 | 0.358695 | 0.156331 | 0.114671 | 0.474804 | 0.394478 |
| standalone_bypass | 0.0 | 4 | 29.895 | 0.145338 | 0.069255 | 0.026620 | 0.350575 | 0.156001 |
| nop | 0.0 | boundary | 3.189 | — | — | — | — | — |

The table above shows pooled errors. The following counts give the number of failed axes out of five. All scored controls passed the boundary, immutability, replay and resource checks. Only nop failed before scoring with `NotImplementedError`.

| Control | R01 | R02 | R03 | R04 | Pooled |
|---|---|---|---|---|---|
| r0_winner | 5 | 5 | 5 | 5 | 5 |
| strong_competent_baseline | 2 | 1 | 1 | 1 | 1 |
| decoupled_or_static | 5 | 5 | 5 | 5 | 5 |
| standalone_bypass | 1 | 1 | 1 | 1 | 1 |

**r0_winner**

| Regime | Identity | State | Context | Expression | Contrast |
|---|---|---|---|---|---|
| R01 | 0.347568 | 0.147548 | 0.099820 | 0.408765 | 0.419055 |
| R02 | 0.359237 | 0.152266 | 0.106439 | 0.420221 | 0.428081 |
| R03 | 0.324001 | 0.139707 | 0.091411 | 0.392948 | 0.411702 |
| R04 | 0.279387 | 0.126988 | 0.080560 | 0.373101 | 0.351631 |

**strong_competent_baseline**

| Regime | Identity | State | Context | Expression | Contrast |
|---|---|---|---|---|---|
| R01 | 0.161636 | 0.080789 | 0.038560 | 0.281896 | 0.193822 |
| R02 | 0.168986 | 0.084493 | 0.041164 | 0.292752 | 0.199509 |
| R03 | 0.161699 | 0.079915 | 0.037500 | 0.278959 | 0.196080 |
| R04 | 0.150352 | 0.075964 | 0.035306 | 0.271157 | 0.181515 |

**decoupled_or_static**

| Regime | Identity | State | Context | Expression | Contrast |
|---|---|---|---|---|---|
| R01 | 0.369500 | 0.159773 | 0.118431 | 0.479005 | 0.400191 |
| R02 | 0.379985 | 0.161916 | 0.123436 | 0.486216 | 0.418211 |
| R03 | 0.345735 | 0.152078 | 0.109207 | 0.467401 | 0.391757 |
| R04 | 0.339558 | 0.151559 | 0.107610 | 0.466594 | 0.367754 |

**standalone_bypass**

| Regime | Identity | State | Context | Expression | Contrast |
|---|---|---|---|---|---|
| R01 | 0.131412 | 0.063553 | 0.024171 | 0.342337 | 0.144842 |
| R02 | 0.151604 | 0.072189 | 0.027941 | 0.354349 | 0.169521 |
| R03 | 0.151611 | 0.071418 | 0.027502 | 0.353573 | 0.164003 |
| R04 | 0.146724 | 0.069862 | 0.026867 | 0.352041 | 0.145636 |

The standalone estimate reproduces all three representation errors to within 1e-6. It exceeds Expression in every regime and the pool. This isolates the effect of using the decoder.

## Reproduction and scope

Run `python3 r1/release/prove.py` from the private authoring directory to check the trajectory reconstruction, archived match, task and submission hashes, contract ceilings, each cohort aggregation, rewards, margins, repeatability and wall budgets. The release folder contains frozen.sha256, build.log, image.txt, validation-seed, the independent metric check and the per-run logs, results and rewards. Earlier pilot data outside this folder are historical. Rebuild from the task environment using the required tag, then use `run-r1.sh oracle <new-suffix> [seed]` or replace oracle with a control name. The runner protects existing evidence. For the independent metric test use `bash r1/release/metrics.sh`. It recomputes all five statistics on one separately drawn cohort per regime and checks six malformed outputs. Maximum absolute scoring difference was below 1.4e-16.

`audit.py` loaded the task through Harbor, scanned files and archive members and refreshed the 11-file public manifest. The solver image contains the model, calibration, weights, contract and shape check only. The development and validation results are direct Docker runs. Independent Role B evaluation is pending.
