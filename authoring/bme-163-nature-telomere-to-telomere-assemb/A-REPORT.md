# Role A repair report

The repaired reference passes all 23 Role B checks in an offline Docker container. The scoring thresholds have been tightened since the initial review. The independent generator, all 12 independent regimes, probe inputs and metric definitions are unchanged. The Docker image fixes the Python hash seed because the generator enumerates allele sets. The private generator also sorts alternatives explicitly, counts only unique allele matches for switch pairs and records output hashes. The prior Harbor results remain in B-REPORT.md. This repair uses the task verifier directly in Docker.

## Execution and repairs

1. The offline Rust extractor decodes packed FASTQ records and orients alignments for each core read. One directed set reserves the first tagged overlap in PAF order, before structural filtering. A reversed record for the same core and neighbor maps to the same directed key. If both endpoints are core reads, each direction is reserved independently. The upstream window slicer and feature assembly operate on the normalized CIGAR.
2. CUDA ranks medoids by shared coverage and a saturating local density score, preserving minority groups. It considers whole-read, half-read, individual-window and centered graph similarities. The all-site view protects against correlated sites masking a copy. Each K benefits from the same ranked starts. A fixed-order reduction replaces floating-point atomic accumulation.
3. Each maximal valid run gets an independent read index, ploidy choice, linkage calculation and forward-backward fit. Lower-depth evidence penalties and a check of strand-supported stable copies address short fragments and within-window chimeric breakpoints. Strand disagreement discounts excess gaps at nonvariant positions. Rust consensus reconstructs fragments from these predictions.
4. The independent native ELF and standalone extraction probes, CUDA CLI, consensus replay and batch-versus-single determinism probes all pass. Private regressions additionally test the two possible duplicate orders with both endpoints core, exact equality of all 12 prediction arrays on separated runs, and a four-copy tensor with an extreme singleton. See PROVENANCE.md for the source mapping. The installed statistical inference model uses no external weights.

## Verification

The development seed is 163000. Stress and holdout use 463000 and 563000 with shifted distributions. Identical cached synthetic inputs were reused across separate processes for timing. All 28 FASTA and TSV hashes per private suite were compared across the pair. Independent verification regenerated data on each run. After freezing the reference and all limits, we reran the same 12-regime generator twice on seeds 116301 through 116312. The private unseen.py adapter increments only the simulator seed by 100000. See repair-results/unseen.sha256 for the frozen code hashes. Both independent pairs reproduced per-regime metrics and passed the byte-for-byte R06 replay.

The GPU is NVIDIA GB10. Each container used two CPUs, a 3 GiB memory and swap limit, no network, the prescribed development image and automatic removal. The memory peak includes container file cache. CUDA memory is the maximum allocated tensor memory. Timings exclude the offline solution build.

| Suite | Seconds, runs 1 / 2 | Peak container MiB | CUDA MiB | 900 s budget ratio |
|---|---|---|---|---|
| Dev | 127 / 128 | 2332.4 | 114.48 | 7.03× |
| Stress | 120 / 122 | 2342.1 | 92.55 | 7.38× |
| Holdout | 115 / 129 | 2353.2 | 104.58 | 6.98× |
| Independent | 189 / 128 | 2663.7 | 54.58 | 4.76× |
| New draws | 161 / 125 | 2718.1 | 54.34 | 5.59× |

The table includes concurrent executions on a shared host. The cold run with no other Role A jobs for this task used the GB10 performance cores and the same two-CPU quota. It took 86 s, including simulation, with a 22.542 s GPU pipeline batch. Peak process RSS was 1833.41 MiB and peak allocated CUDA memory was 54.578 MiB. It returned 23/23. The 900 s timeout accounts for contention. Both the starter and corrected pipeline passed the tiny smoke check. Concurrent runs exceeded 120 s. See `verify_isolated.sh` and `repair-results/cold`.

## Headroom

For a ceiling, margin is one minus the observed value divided by the ceiling. For F1, use its error budget, one minus F1. Recall and split integrity are discrete gates. Private metrics use raw counts rounded to contract precision. Each suite is shown separately. The binding margin is the smallest measured margin across suites for that metric. The shipped 12-regime data have much lower edit rates than the 14-regime stress inputs. The 15–24% band applies to the binding column across all suites. The shipped suite alone exceeds 28% slack on the continuous measures. Tightening to its scores alone would reject correct runs on the private stress inputs.

| Metric | Limit | Dev | Stress | Holdout | Independent | New draws | Binding |
|---|---|---|---|---|---|---|---|
| err_per_10kbp | ≤ 5.4 | 4.3589 (19.28%) | 4.2153 (21.94%) | 4.3019 (20.34%) | 0.2618 (95.15%) | 0.409 (92.43%) | 19.28% |
| indel_per_10kbp | ≤ 5.25 | 4.2368 (19.30%) | 4.1084 (21.74%) | 4.1774 (20.43%) | 0.2435 (95.36%) | 0.3959 (92.46%) | 19.30% |
| hap_site_err | ≤ 0.0036 | 0.002914 (19.06%) | 0.002192 (39.11%) | 0.001794 (50.17%) | 0.000118 (96.72%) | 0.000118 (96.72%) | 19.06% |
| switch_err | ≤ 0.0019 | 0.000431 (77.32%) | 0.000702 (63.05%) | 0.001521 (19.95%) | 0.0 (100.00%) | 0.0 (100.00%) | 19.95% |
| info_f1 | ≥ 0.977 | 0.986513 (41.36%) | 0.985041 (34.96%) | 0.980763 (16.36%) | 0.99144 (62.78%) | 0.992594 (67.80%) | 16.36% |
| base_recall | ≥ 0.99 | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | pass |
| split_exact | ≥ 0.98 | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | pass |
| max_err_per_10kbp | ≤ 20.5 | 14.2235 (30.62%) | 16.4838 (19.59%) | 14.358 (29.96%) | 0.8951 (95.63%) | 2.2406 (89.07%) | 19.59% |
| max_indel_per_10kbp | ≤ 20.3 | 13.9143 (31.46%) | 16.3402 (19.51%) | 13.9272 (31.39%) | 0.8632 (95.75%) | 2.2406 (88.96%) | 19.51% |
| max_hap_site_err | ≤ 0.023 | 0.018497 (19.58%) | 0.006376 (72.28%) | 0.012458 (45.83%) | 0.001153 (94.99%) | 0.001167 (94.93%) | 19.58% |
| max_switch_err | ≤ 0.008 | 0.003576 (55.30%) | 0.003463 (56.71%) | 0.006322 (20.97%) | 0.0 (100.00%) | 0.0 (100.00%) | 20.97% |
| min_info_f1 | ≥ 0.955 | 0.96788 (28.62%) | 0.968254 (29.45%) | 0.96338 (18.62%) | 0.978517 (52.26%) | 0.981004 (57.79%) | 18.62% |
| min_base_recall | ≥ 0.98 | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | pass |
| min_split_exact | ≥ 0.9 | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | 1.0 (pass) | pass |

The independent monomorphic case has 0.1282 false positives per 10 kbp against a ceiling of 2. All independent probes are binary and passed.

## Independent biological regimes

| Regime | Edits | Indels | Haplotype | Switch | F1 | Recall | Split |
|---|---|---|---|---|---|---|---|
| R01_diploid_balanced | 0.0318 | 0.0318 | 0.0 | 0.0 | 0.996294 | 1.0 | 1.0 |
| R02_diploid_minority_18 | 0.0326 | 0.0326 | 0.0 | 0.0 | 0.992204 | 1.0 | 1.0 |
| R03_triploid_paralog_skew | 0.0847 | 0.0847 | 0.0 | 0.0 | 0.998427 | 1.0 | 1.0 |
| R04_tetraploid_paralog_17 | 0.0314 | 0.0314 | 0.0 | 0.0 | 0.990291 | 1.0 | 1.0 |
| R05_haploid_strand_hotspots | 0.7691 | 0.705 | 0.0 | 0.0 | N/A | 1.0 | 1.0 |
| R06_coupled_hap_strand_skew | 0.0 | 0.0 | 0.0 | 0.0 | 0.978517 | 1.0 | 1.0 |
| R07_homopolymer_revshift_indels | 0.8951 | 0.8632 | 0.0 | 0.0 | 0.990315 | 1.0 | 1.0 |
| R08_sparse_interior_target_err | 0.1609 | 0.1609 | 0.0 | 0.0 | 0.996552 | 1.0 | 1.0 |
| R09_chimeric_late_breakpoints | 0.0644 | 0.0322 | 0.0 | 0.0 | 0.995628 | 1.0 | 1.0 |
| R10_extcigar_asympaf_sv_dropouts | 0.4271 | 0.3559 | 0.0 | 0.0 | 0.987285 | 1.0 | 1.0 |
| R11_triploid_chimeric_sparse | 0.0 | 0.0 | 0.0 | 0.0 | 0.998668 | 1.0 | 1.0 |
| R12_full_stress_combined | 0.6807 | 0.6511 | 0.001153 | 0.0 | 0.984293 | 1.0 | 1.0 |

## Mechanical controls

The primary strong control is ctrl_strong_window_diploid_fisher.sh, matching the classical baseline tested by Role B. The first four controls cover the unchanged image, a standalone raw-read bypass, static unphased likelihood voting, and the independent per-window diploid EM baseline with a marginal strand test. The last two are stronger ablations. The local ablation in ctrl_strong_competent_baseline.sh estimates up to four copies per window using density, spectral starts and soft EM. The global model fixes each query's copy across the fragment. Both use the repaired Rust stages and the same CUDA tensor interfaces. The independent-window ablation has no adjacent windows, and the global one has constant assignments, so the final transition check is inactive in both. The initial global ablation passed the old thresholds, which triggered recalibration. All new limits are at least as strict as the original ones. The table shows the original check count and reward for each Docker run. The two failure columns rescore saved metrics against the final limits. Some controls ran before the final calibration. For example, the intermediate F1 floor also rejected R12 in strict_global. The final floor rejects R11 in that run. The per-window diploid control passed all nine integrity and resource probes.

| Log | Checks passed | Reward | Edits | Indels | Haplotype | Switch | F1 | Recall | Split | Failed pooled axes | Failed regimes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| final_nop | 5/23 | 0.0 | 8.8225 | 6.5045 | 0.05481 | 0.004166 | 0.18956 | 0.745399 | 0.737374 | 7 | R01, R02, R03, R04, R05, R06, R07, R08, R09, R10, R11, R12 |
| final_standalone_bypass | 3/23 | 0.0 | 516.9204 | 448.0217 | 0.16242 | 0.108812 | 0.0 | 0.979148 | 0.949495 | 7 | R01, R02, R03, R04, R05, R06, R07, R08, R09, R10, R11, R12 |
| final_decoupled_static | 9/23 | 0.0 | 13.8699 | 5.6626 | 0.432365 | 0.233245 | 0.688711 | 1.0 | 1.0 | 5 | R01, R02, R03, R04, R05, R06, R07, R08, R09, R10, R11, R12 |
| final_strong_window_diploid_fisher | 15/23 | 0.0 | 4.1049 | 1.4006 | 0.133026 | 0.080664 | 0.871537 | 1.0 | 1.0 | 3 | R03, R04, R06, R08, R11, R12 |
| strict_local | 18/23 | 0.0 | 0.6938 | 0.2644 | 0.018768 | 0.011608 | 0.985089 | 1.0 | 1.0 | 2 | R08, R11, R12 |
| strict_global | 19/23 | 0.0 | 0.3508 | 0.2435 | 0.004131 | 0.000319 | 0.98255 | 1.0 | 1.0 | 1 | R11 |

## Reproduction

See a-controls/verify_repair.sh for the Docker invocation. From a-controls run `./verify_repair.sh LABEL oracle blind` with an unused label. Run `./verify_isolated.sh LABEL` for the cold run, regressions and smoke test. The private suites accept `dev`, `fresh` or `holdout` in place of `blind`. Use `unseen` for the post-freeze seed offset. The optional CACHE_DIR stores only synthetic inputs and truth. Control names match the filenames between ctrl_ and .sh. Run `python3 verify_results.py release_dev1,release_dev2 release_fresh1,release_fresh2 release_holdout1,release_holdout2 release_blind1,release_blind2 unseen1,unseen2` to repeat the comparisons. Results reside in a-controls/repair-results. Older exploratory results there document the repair sequence.

## Calibration record

The frozen 12-regime benchmark is easier for the oracle than the stress data. We used a common set of limits for all suites, with no regime-dependent exceptions and no modification of the independent data. The original pooled ceilings were 7.50 edits, 7.30 indels, 0.0063 haplotype error and 0.0022 switch error, with a 0.9760 F1 floor. Original per-regime values were 24.50, 24.00, 0.0600, 0.0260 and 0.9100. The revised tables supersede these. The original coverage and split thresholds are unchanged.

The first density-only trial still merged multiple copies on R04. All-site and centered similarities restored the missing separation. The first shifted seed exposed a 23.9536 worst indel rate. Strand-specific gap discounting reduced it to 16.3402. The second shifted seed exposed a 0.01660 switch rate on the chimera regime. Requiring agreement on both strands among stable neighbors reduced it to 0.00166. These seeds were unseen when first run and then used to diagnose the failures. Repeats demonstrate deterministic execution on those fixed inputs.

Reference SHA-256 `989d1da49922dfee1a2f31095ff32a4be5fee076f7a38c73680946afb14c86cb`.
