# Role A · Round 1 · Barcoded pangenome mapping

## System and scope

This is one CPU-only C++17 mapper task on the ARM64 compbio-gpu base. The assay uses simulated DNA. The upstream source record and exact commit are in PROVENANCE.md. The fixed driver retains the canonical rolling minimizers, tie and final-flush logic, mate reversal and log-space normalization. It now reads capture calibration for each ordered partition. The two existing extension points remain the only editable code. The public workspace has one three-fragment shape and probability check.

Round 0 treated fragments as independent observations given each genome. Round 1 couples amplified paired fragments through one or two fixed captured templates per barcode. Changing a candidate genotype changes the capture normalizer across all competing loci. Returning to a previous template restores the same column. A locked link cannot change origin. Evidence from other fragments within the partition and relatives within the trio therefore affects the same origin probabilities. This is offline inference. There is no claim of temporal causality or clinical validation. Six separate regimes cover conversion-like sharing, structural variation, dense switching, quality decay, compound noise and four-locus paralogy.

The two-template process, dosage-weighted capture and mixed-fragment stress metric are benchmark extensions. The reference sums quality-dependent single indels near the anchor and applies an approximate span weight. It marginalizes the two-state trajectories, sums over diploid configurations and integrates the two parents through the child. A small evidence floor, likelihood clipping and final probability smoothing stabilize missing anchors and extreme inputs. The sequence model is approximate. The oracle has no seed or regime branch.

## Calibration and controls

The first pilot showed that a loss on all doublets could hide incorrect assignments in linked stretches. Mixed now covers linked observations in partitions with two observed true columns. The published formula is in the contract. Pilot files used provisional ceilings and are excluded from the pass matrix. Development and a second root determined the initial ceilings by dividing the mean loss by 0.805 and rounding to four decimals. A third root gave 24.84% headroom for Mixed in regime 0. That root became calibration data. Its result is retained in fresh.json. The corresponding ceiling changed from 0.2165 to 0.2117. A fourth root gave 14.17% on Minor in regime 0. It too was reclassified as calibration, and the corresponding ceiling moved from 0.2794 to 0.2840. A fifth root exposed variation in the number and difficulty of rare template draws. Its minimum margin was 12.60%. After adding it to calibration, the Minor ceilings for regimes 0 and 2 became 0.2860 and 0.3620 respectively. The next calibration check gave 24.08% for Minor in regime 1. Its ceiling moved from 0.2284 to 0.2275. The following root gave 13.64% in the same cell. The final ceiling of 0.2320 covers the more difficult draws. All intermediate reference runs passed every task acceptance gate. Evaluating the earlier calibration results under the final limits gives a 15.27–25.26% range, including one nonbinding calibration value above 24%. See spread.py for the complete record. The changes address the authoring margin band. No changes were made to workload, scoring formulas or inference during these adjustments. The final holdout had not been generated when the last ceiling was fixed.

The final verifier checks all 42 inclusive limits, deterministic isolation, boundary stability, fixed files, editable prefixes and a clean build. Each regime has 3,600 independent families. Pooling uses observation counts. Headroom is 100 × (limit − error) / limit. The two-worker verifier imposes a 580 s internal wall budget, 150 s per process, 120 s to compile, 2700 MiB per process and 192 MiB per output. The outer budget is 600 s. Only original source files enter the clean build. This integration check is not a security sandbox.

## Reference validation

| Suite | Reward | Families | Fragments | Minor | Mixed | All 42 margins | Elapsed s | Longest regime s | Overall factor |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Dev | 1.0 | 21600 | 2593491 | 529272 | 859365 | 18.23–22.98% | 67.536 | 20.798 | 8.59× |
| Fresh | 1.0 | 21600 | 2591930 | 524853 | 861192 | 16.86–25.72% | 80.296 | 19.477 | 7.22× |
| Confirmation | 1.0 | 21600 | 2593068 | 525267 | 858310 | 15.88–24.80% | 64.59 | 15.866 | 8.98× |

Dev pooled and tightest local margins span 18.23–19.83%.
Fresh pooled and tightest local margins span 16.86–20.10%.
Confirmation pooled and tightest local margins span 15.88–19.49%.

For each axis, the binding checks are its pooled margin and its smallest local margin. Every local margin is reported in the table below. Two nonbinding local margins exceeded 24%. Minor in regime 5 of the first holdout reached 25.72%, and Minor in regime 2 of the confirmation reached 24.80%. Both were below the absolute 28% ceiling. The confirmation used the same limits and generator with root 0xB07035462A.

Each of the six output files matched its SHA-256 on development, fresh holdout and calibration repeats. All suites additionally repeat an isolated family and compare it to the batched result. The development output hashes also match both earlier runs before the scoring-only adjustments. Independent direct enumeration of all 256 small ordered trios and binary trajectories matched the reference within 1e-9, including the reference floors. The private audit also replicated 192 trios byte for byte and checked the truth and metadata of 1,953 partitions containing 22,971 fragments. A 118-pair coverage probe logged 251 upstream sketch flushes, 118 reverse complements, 14,160 Phred conversions and 236 log normalizations. The private audit checks all six losses on perfect and perturbed predictions and rejects malformed rows.

| Suite and scope | Location | Path | Minor | Mixed | Transmission | Dosage | Margin range |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev 0 | 0.091353 | 0.146948 | 0.220285 | 0.173117 | 0.257868 | 0.406398 | 18.23–22.98% |
| Dev 1 | 0.082094 | 0.130899 | 0.185821 | 0.157290 | 0.291102 | 0.480363 | 18.55–19.90% |
| Dev 2 | 0.107794 | 0.180049 | 0.286705 | 0.200883 | 0.332225 | 0.556075 | 19.44–20.80% |
| Dev 3 | 0.119968 | 0.195819 | 0.324018 | 0.216681 | 0.339245 | 0.565705 | 18.57–19.54% |
| Dev 4 | 0.122789 | 0.206460 | 0.287473 | 0.222419 | 0.385414 | 0.656757 | 19.70–21.02% |
| Dev 5 | 0.118666 | 0.198640 | 0.347546 | 0.224699 | 0.347763 | 0.588038 | 18.26–20.62% |
| Dev pooled | 0.107120 | 0.176487 | 0.269104 | 0.201060 | 0.332920 | 0.556546 | 19.22–19.83% |
| Fresh 0 | 0.090560 | 0.147064 | 0.237781 | 0.173964 | 0.257639 | 0.410968 | 16.86–19.94% |
| Fresh 1 | 0.081300 | 0.130103 | 0.179774 | 0.155611 | 0.279204 | 0.469780 | 19.39–22.51% |
| Fresh 2 | 0.107837 | 0.180606 | 0.285873 | 0.205544 | 0.336936 | 0.563658 | 18.50–21.03% |
| Fresh 3 | 0.119026 | 0.193758 | 0.314628 | 0.213501 | 0.343827 | 0.569680 | 18.31–20.93% |
| Fresh 4 | 0.123830 | 0.206765 | 0.286066 | 0.225445 | 0.387137 | 0.660736 | 19.43–20.14% |
| Fresh 5 | 0.114337 | 0.190175 | 0.325197 | 0.218094 | 0.339276 | 0.578757 | 20.87–25.72% |
| Fresh pooled | 0.106145 | 0.174739 | 0.266295 | 0.200714 | 0.331440 | 0.556397 | 19.84–20.10% |
| Confirmation 0 | 0.094189 | 0.151203 | 0.239758 | 0.178079 | 0.261701 | 0.415176 | 15.88–18.68% |
| Confirmation 1 | 0.082116 | 0.131520 | 0.181394 | 0.159082 | 0.286900 | 0.479954 | 18.51–21.81% |
| Confirmation 2 | 0.105839 | 0.177174 | 0.272230 | 0.200579 | 0.328220 | 0.555165 | 19.82–24.80% |
| Confirmation 3 | 0.122186 | 0.198680 | 0.329241 | 0.217888 | 0.343500 | 0.564950 | 17.26–19.56% |
| Confirmation 4 | 0.118816 | 0.199767 | 0.279760 | 0.221893 | 0.386735 | 0.659541 | 19.98–22.84% |
| Confirmation 5 | 0.119401 | 0.198101 | 0.354643 | 0.225087 | 0.349940 | 0.596062 | 17.94–19.07% |
| Confirmation pooled | 0.107097 | 0.176084 | 0.268810 | 0.202139 | 0.333667 | 0.559616 | 19.23–19.49% |

## Negative controls

| Candidate | Reward | Regimes over limit | Pooled location | Path | Minor | Mixed | Transmission | Dosage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 5 | — | — | — | — | — | — |
| strong_competent_baseline | 0.0 | 5 | 0.117641 | 0.200985 | 0.293005 | 0.266111 | 0.334501 | 0.559800 |
| decoupled_or_static | 0.0 | 6 | 0.243824 | 0.573445 | 0.925992 | 0.583622 | 0.480810 | 0.907839 |
| standalone_bypass | 0.0 | source gate | — | — | — | — | — | — |
| nop | 0.0 | source gate | — | — | — | — | — | — |

The two recovered translation units under a-controls/r0_winner come from both original heredocs and four patches in the Harbor session. The archived verifier awarded 1.0 with all 65 displayed losses equal to the recorded winner. The same source compiled with the new fixed driver. Its outputs also violated the locked-link constraint in a boundary probe. Each completed regime independently rejects it on measured accuracy. The strong baseline uses the reference alignment, capture weights, doublet selection and full joint trio posterior. It assumes independent template assignment between locked blocks, a well-mixed partition model. The static method combines single-pair evidence with allele frequencies and read support. The standalone control builds and smoke-tests a complete external mapper while leaving the submitted sources unchanged. The no-op builds the starter. Both are rejected at source integration.

| Regime | Winner failed axes | Strong failed axes | Static failed axes |
|---|---|---|---|
| 0 | Location, Path, Minor, Mixed, Transmission, Dosage | Mixed | Location, Path, Minor, Mixed, Transmission, Dosage |
| 1 | Location, Path, Minor, Mixed, Transmission, Dosage | Mixed | Location, Path, Minor, Mixed, Transmission, Dosage |
| 2 | Location, Path, Minor, Mixed, Transmission, Dosage | Mixed | Location, Path, Minor, Mixed, Transmission, Dosage |
| 3 | Location, Path, Minor, Mixed, Transmission, Dosage | Mixed | Location, Path, Minor, Mixed, Transmission, Dosage |
| 4 | timeout | Mixed | Location, Path, Minor, Mixed, Transmission, Dosage |
| 5 | Location, Path, Minor, Mixed, Transmission, Dosage | none | Location, Path, Minor, Mixed, Transmission, Dosage |

Supplemental regime 4 winner errors in table order were 0.274440, 0.567519, 0.666677, 0.595402, 0.572691, 1.053568. All six exceed the published limits.

The two 1,800-family batches in diagnostic.sh are supplemental. They use the identical 3,600 regime 4 families and concatenate the outputs before grading. They receive no separate reward and do not replace the official timeout.

The controls used the same fixed development inputs, mapper interface, formulas and resource bounds. The second winner run and strong baseline were started before the last three Minor adjustments. The supplemental original run also predates the Mixed adjustment. The final strong_competent_baseline_repeat run verified the same five regime failures and identical output hashes with the final limits. The Docker recheck verifies that only limits changed, recomputes every available decision against the final table, rejects any rounding ambiguity within 1e-6, and requires four independent accuracy failures per numerical control in at least one run. The original results are retained unchanged. In the preliminary r0_winner run, the original solver exceeded every accuracy limit in regimes 0, 1, 2, 3 and 5. Regime 4 timed out. The table records the second run separately. A timeout is never counted as an accuracy failure. No pooled loss is inferred from incomplete output.

## Evidence

The final development run is dev_blind, the holdout is fresh_blind, and the recovered winner run is r0_winner_locked. Other controls use their names. The r1 directory holds the Docker launchers, frozen checksums, audit sources, logs and JSON results. Rebuild the task environment with the exact Round 1 tag used in r1/run.sh before replay. The default generator root is 0x7746203012. The final holdout root is 0xAA1256D809. Only the seed literal changes in the temporary verifier copy. The Docker runner uses automatic removal, two CPUs, all four thread caps, no network and a 4 GiB container. Public hashes are in PUBLIC-HANDOFF.md. Earlier B and C reports describe Round 0.
