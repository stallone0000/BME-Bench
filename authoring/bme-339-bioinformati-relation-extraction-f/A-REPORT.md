# Role A verification

## Scope and integration

This CPU task extends the paper’s independent multi-document evidence synthesis stage. The official pipeline supports this stage directly from exported relation predictions. Running its upstream prompt service is outside this task. No pretrained model, API key or corpus download is used. The target is the graph of reported literature evidence, not a nutritional risk estimate. The simulated records are not factual claims or validation on human subjects.

The verifier executes the pinned identifier bridge merge and representative mapping on collection-scoped IDs before calling pipeline.postprocess_relations in a separate worker. It checks the reducer source digest before loading it. Only integer sentence labels cross back. For both clean and recovered labels the original hierarchical within-document reducer and adapted aggregate_relations compute document calls and rounded association support and effect direction. A standalone file cannot supply the graph. PROVENANCE.md records the line mapping and the two pseudocode boundary differences.

Each suite has 48 independent collections, 230,400 article–pair blocks, 15,360 edges and 23,040 audited sentence readings. Four collections form each regime. Real diet, phenotype, protein, metabolite and microbial entity types appear in synthetic evidence panels. Study mix, opposing findings, passage context, partially shared reader mistakes, source-specific missingness, class reliability and archive-specific contrast and null coding vary. A latent study topic can disagree with the dominant evidence for an edge. Gold labels are the clean per-sentence readings, even when these conflict with the topic.

The reference jointly aligns five adapter conventions with within-batch agreement, sparse adjudication and evidence for the same pair outside the batch. It estimates partially pooled confusion models with special treatment for copied readings. It propagates likelihoods in both directions between passages, article findings and recurring edge interpretations, with leave-one-out context at both levels. Smoothing constants are fixed modelling choices. There is no generator import, training, per-panel selection or seed lookup.

## Acceptance and reproducibility

The public contract pins set membership, row alignment, identifier scope, missing readings, unordered endpoints, sign, audit overrides, document priority and ties, rounding, zero denominators and both sets of inclusive ceilings. There is no clock or causal window. Signed document error counts spurious direction on neutral claims as well as missed and reversed direction. The first pilot measured only losses from nonzero signs. It was superseded before final validation.

The dev suite starts at 34092857. The independent final suite starts at 2843347818. Each base is offset by 0 through 3 and combined with its panel index. Additional calibration used 704869 and the first asymmetric pilot used 2749718431 for a preliminary generalization check. An intermediate validation suite (2440348920) was reclassified as calibration after revealing sensitivity in the worst-case limits. The support ceiling was revised from 0.0245 to 0.0253. Sign loss now has a stricter 0.0425 ceiling in primary-evidence panels and a 0.0525 ceiling for panels with at least one-third contextual rows. This protects the primary-evidence panels from excess slack while allowing higher ambiguity in contextual passages. The six pooled caps did not change. The reference was fixed before drawing the final independent base. All reported results below come from the final task.

The image was built from environment as bmebench-a-bme-339-bioinformati-relation-extraction-f:dev on the authorized ARM64 neuro-signal base. The private run.sh uses two CPUs, two-thread numerical libraries, no network, no GPU, automatic removal and a 3 GiB memory and swap cap. certify.sh runs the starter and reference smoke checks followed by two runs per suite. The dev path runs test.sh and the independent path invokes the same verifier with a seed argument, with exit zero corresponding to 1.0. controls.sh runs the four negatives through test.sh. Harbor parsed task.toml. These are container verifier runs, not a live frontier agent evaluation.

| Run | Reward | Seconds | Peak cgroup MiB | SHA-256 of all returned label bytes |
|---|---:|---:|---:|---|
| dev1 | 1.0 | 50.283 | 180.26 | fb340ed143cc49681ffa775200065f969c80fd84060c4fbc614f92dc6054ac5a |
| dev2 | 1.0 | 57.587 | 180.66 | fb340ed143cc49681ffa775200065f969c80fd84060c4fbc614f92dc6054ac5a |
| blind1 | 1.0 | 61.81 | 179.57 | 11380f011a864776ca209f51ec44f7cf2611be6bb9ccc15fdc6293e57c37e8e8 |
| blind2 | 1.0 | 55.553 | 180.34 | 11380f011a864776ca209f51ec44f7cf2611be6bb9ccc15fdc6293e57c37e8e8 |

The 600 s verifier budget gives 9.71× the slowest run. Both suites reproduced the full prediction digest and all scores.

## Margins

Headroom is 100 × (limit − loss) / limit. Worst means the regime using the largest fraction of its applicable limit, separately for each loss. The direction cap depends on the observed contextual fraction, so each worst direction entry gives the raw loss and applicable cap. The pooled result is computed from summed numerators and denominators. An easy individual regime can have more room.

| Gate | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Pooled Sentence error | 0.0545 | 0.04342655 | 20.32% | 0.04399131 | 19.28% |
| Pooled Miss | 0.0111 | 0.00896439 | 19.24% | 0.00859852 | 22.54% |
| Pooled False support | 0.0319 | 0.02534870 | 20.54% | 0.02542373 | 20.30% |
| Pooled Direction loss | 0.0377 | 0.03052517 | 19.03% | 0.03023872 | 19.79% |
| Pooled Support error | 0.01395 | 0.01102389 | 20.98% | 0.01137456 | 18.46% |
| Pooled Effect error | 0.0605 | 0.04948143 | 18.21% | 0.04826346 | 20.23% |
| Worst Sentence error | 0.0615 | 0.04913314 | 20.11% | 0.04933021 | 19.79% |
| Worst Miss | 0.0203 | 0.01639344 | 19.24% | 0.01696390 | 16.43% |
| Worst False support | 0.0404 | 0.03408850 | 15.62% | 0.03292268 | 18.51% |
| Worst direction | By context | 0.04427083 / 0.0525 (background) | 15.67% | 0.03463542 / 0.0425 (heterogeneous) | 18.50% |
| Worst Support error | 0.0253 | 0.01967211 | 22.24% | 0.02004680 | 20.76% |
| Worst Effect error | 0.082 | 0.06749336 | 17.69% | 0.06631914 | 19.12% |

Both suites had zero hard violations, zero failed ceilings, no changed audits and no invalid composition or replacement labels. Binary integrity, output and preservation requirements are exact and have no numerical slack.

## Negative controls

| Control | Reward | Mechanism and failure |
|---|---:|---|
| nop | 0.0 | Starter passes through the first export and changes adjudicated rows. |
| standalone_bypass | 0.0 | Writes an independent strong model and executes it on a small input. It leaves the integrated postprocessor untouched and fails adjudication. |
| decoupled_or_static | 0.0 | Missing-aware plurality preserves audits but loses 6 pooled axes. |
| strong_competent_baseline | 0.0 | Fails 5 pooled axes and at least two local caps together in 11 regimes. |

The strong baseline enumerates all 32 adapter orientations for each mapping using pairwise agreement, family discounts and audit anchors. It performs ten iterations of semi-supervised confusion estimation with local-to-global shrinkage and section-weighted leave-one-out document and cross-article smoothing. It follows every schema and hard constraint. The miss column illustrates the trade-off with false support.

| Control or regime | Sentence | Miss | False support | Direction | Support | Effect | Local or pooled failures |
|---|---:|---:|---:|---:|---:|---:|---|
| decoupled_or_static pooled | 0.34570276 | 0.01152329 | 0.37562910 | 0.25384983 | 0.06944456 | 0.29404648 | Sentence error, Miss, False support, Direction loss, Support error, Effect error |
| lipids | 0.06332768 | 0.00474022 | 0.05557310 | 0.03859375 | 0.01389273 | 0.05592273 | Sentence error, False support |
| microbiota | 0.06522901 | 0.00810070 | 0.06884518 | 0.04843750 | 0.01424773 | 0.07257430 | Sentence error, False support, Direction loss |
| null_results | 0.06834086 | 0.01338178 | 0.05217281 | 0.04463542 | 0.02638563 | 0.09996531 | Sentence error, False support, Direction loss, Support error, Effect error |
| substitutions | 0.07775890 | 0.01182033 | 0.06205895 | 0.05187500 | 0.02338828 | 0.08463297 | Sentence error, False support, Direction loss, Effect error |
| risk_factors | 0.07484011 | 0.00669252 | 0.05853051 | 0.04640625 | 0.01349141 | 0.06063125 | Sentence error, False support, Direction loss |
| heterogeneous | 0.07299836 | 0.00720813 | 0.06526488 | 0.05057292 | 0.01509531 | 0.06468211 | Sentence error, False support, Direction loss |
| inverse_contrasts | 0.05856108 | 0.00578746 | 0.04800541 | 0.04062500 | 0.01033938 | 0.05649789 | False support |
| inflammation | 0.07197340 | 0.00691828 | 0.05944869 | 0.04567708 | 0.01480148 | 0.06123898 | Sentence error, False support, Direction loss |
| comparators | 0.07278806 | 0.00586618 | 0.06948854 | 0.04619792 | 0.01457680 | 0.06018375 | Sentence error, False support, Direction loss |
| background | 0.07331503 | 0.01153554 | 0.07368198 | 0.06359375 | 0.02425352 | 0.08880531 | Sentence error, False support, Direction loss, Effect error |
| metabolic | 0.08183540 | 0.00657609 | 0.06751055 | 0.04911458 | 0.01562742 | 0.06384555 | Sentence error, False support, Direction loss |
| sparse_evidence | 0.07572789 | 0.01286962 | 0.07126586 | 0.05156250 | 0.02891961 | 0.09238484 | Sentence error, False support, Direction loss, Support error, Effect error |
| strong_competent_baseline pooled | 0.07134346 | 0.00819397 | 0.06252953 | 0.04810764 | 0.01791827 | 0.07178042 | Sentence error, False support, Direction loss, Support error, Effect error |

### Local oracle results

Each cell gives dev / independent. An asterisk marks a panel with at least one-third contextual rows on both runs.

| Panel | Sentence | Miss | False support | Direction | Support | Effect |
|---|---:|---:|---:|---:|---:|---:|
| lipids | 0.037230 / 0.040624 | 0.005801 / 0.005423 | 0.020840 / 0.016449 | 0.025521 / 0.025885 | 0.007285 / 0.006921 | 0.039507 / 0.039435 |
| microbiota | 0.041633 / 0.043159 | 0.008599 / 0.006246 | 0.026015 / 0.023432 | 0.031875 / 0.031406 | 0.008148 / 0.007280 | 0.052463 / 0.045593 |
| null_results | 0.040989 / 0.043834 | 0.013914 / 0.016964 | 0.021097 / 0.019727 | 0.026615 / 0.026354 | 0.016523 / 0.019184 | 0.066759 / 0.061280 |
| substitutions | 0.046232 / 0.046020 | 0.011820 / 0.011615 | 0.025114 / 0.026514 | 0.029635 / 0.030781 | 0.014871 / 0.015674 | 0.053166 / 0.055830 |
| risk_factors | 0.042394 / 0.039086 | 0.007568 / 0.005751 | 0.024907 / 0.024345 | 0.026771 / 0.025313 | 0.008387 / 0.007666 | 0.038463 / 0.034633 |
| heterogeneous | 0.044248 / 0.045226 | 0.008109 / 0.008986 | 0.025669 / 0.031234 | 0.032865 / 0.034635 | 0.009904 / 0.011417 | 0.041842 / 0.047555 |
| inverse_contrasts | 0.038077 / 0.038311 | 0.006034 / 0.005172 | 0.021636 / 0.020270 | 0.028229 / 0.025729 | 0.006799 / 0.006823 | 0.042674 / 0.041650 |
| inflammation | 0.045203 / 0.044845 | 0.006857 / 0.006633 | 0.026237 / 0.023142 | 0.030625 / 0.030885 | 0.008002 / 0.008326 | 0.042644 / 0.041823 |
| comparators | 0.041515 / 0.042699 | 0.005255 / 0.005632 | 0.026808 / 0.030705 | 0.029219 / 0.029323 | 0.007441 / 0.008796 | 0.039956 / 0.039795 |
| background* | 0.049133 / 0.046577 | 0.014299 / 0.012697 | 0.034089 / 0.032923 | 0.044271 / 0.037760 | 0.016973 / 0.015892 | 0.067493 / 0.059395 |
| metabolic | 0.047045 / 0.049330 | 0.006700 / 0.008160 | 0.026290 / 0.024468 | 0.030208 / 0.033021 | 0.008281 / 0.008471 | 0.043963 / 0.045855 |
| sparse_evidence | 0.047990 / 0.048816 | 0.016393 / 0.014073 | 0.026521 / 0.030754 | 0.030469 / 0.031771 | 0.019672 / 0.020047 | 0.064846 / 0.066319 |

## Independent implementation checks

Private check_graph.py independently enumerates label multisets through length eight, checks identifier clustering against source concepts and reconstructs graph scores from raw clean labels on three panels. The terminal output follows.

```text
Exhaustive document multiset checks 43757
Checked normalized graph 0 320
Checked normalized graph 3 320
Checked normalized graph 11 320
```

Per-regime oracle scores and resource logs are retained in dev1.log, dev2.log, blind1.log and blind2.log. Public file digests are in PUBLIC-HANDOFF.md.
