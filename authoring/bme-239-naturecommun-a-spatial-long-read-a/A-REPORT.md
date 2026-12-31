# Role A repair after the independent Round 2 review

**Ready for Role B.** Both independent audit defects were repaired in the inference path. All five effective headrooms are within 15%–24% on the development and final validation suites. The minimum across the 22 checks for each loss is the binding margin. The independent pooled spatial check alone has 24.69% margin. Its combined wash check binds at 18.98%. The family and phantom margins are slightly under the aspirational 18% mark but clear the 15% floor. Secondary checks with more margin are included in the complete table.

| Binding headroom | Spatial | Family | Phantom | Lost representative | Escape |
|---|---:|---:|---:|---:|---:|
| Development | 20.26% | 18.42% | 21.32% | 18.36% | 19.36% |
| Independent validation | 18.98% | 17.99% | 17.94% | 18.80% | 18.29% |

The validation draw contains 99,960 reads across 152 panels with 24,391 authentic molecules and 9,704 recombinant reads. The public scan covered all 24 shipped files. Harbor 0.28.0 loaded the task, the twelve public hashes match PUBLIC-HANDOFF.md, and all four fixed copies match their originals. No symlinks or provenance leaks were found. The private evidence is under repair/. See finalcheck.log, checked.log, the raw verifier receipts and the two 608-batch commitment hashes in A-STATUS.json.

## Outcome and evidence

The repaired solution passed the unmodified independent verifier before any extension. The 76 original panels, scorer, limits and checks remain mandatory. The release adds 76 independent panels, 60 preparation-specific checks, 25 combined checks and one additional streaming integrity check. Only CONTRACT.md changed on the twelve-file public surface. The table at the end covers every continuous limit.

Both Role B defects affected online inference. A close mapped extent could overwhelm many bases of disagreement, and the old maximum-link rule let an intermediate observation join two unrelated groups. The new rule checks every existing member, limits observed UMI edit distance to two, requires compatible surviving splice junctions and endpoints, and ranks admissible groups by mean affinity. It tests distinct catalog hits and confidence at differing bases before grouping. The native scorer reduces the correction prior when independent nearby fragment keys are frequent. The tagged, mapped short-read catalog is cached by gene, with no persistent state between panels.

Calibration now accumulates plausible exact matches only from the current and prior intervals. It takes a median distance per key, then a gene median and scaled median absolute deviation with bounds and a small-sample uncertainty term. This keeps abundant PCR copies from dominating the dispersion. The fitted width enters both the standardized residual and the peak likelihood in infer.cpp. Competing inserts can veto weak calls even for repeated recombinant cassettes. The algorithm abstains on a novel singleton with an invalid suffix or evidence of a base error. These choices trade spurious families against missed authentic reads.

The fixed Stream still invokes the inherited split-barcode detector, the original k-mer and local alignment front end, the two editable hooks and the inherited duplicate reducer. Native alignment scores marginalize uncertain cuts in the cassette. The reducer selects by exon count, mapped span and read ID. The isolated worker releases one batch at a time. No panel sequence, regime label, seed, verifier output or later observation is embedded in the reference. See PROVENANCE.md for the code and paper mapping and the limits of the synthetic model.

## Focused regressions

On the original crowd panel 730300, the independent review found 25 mixed families among 151 reports. The repair produced 2 among 174, both at Hamming distance one. Family loss was 0.057746, lost representative loss 0.096386 and escape 0.210526. The public smoke passed for both the starter and compiled reference in repair/smoke/log. The test in repair/probe.py also checks a clean high-confidence neighbor pair with either, neither and both catalog entries present, and pairwise UMI diameter across successive batches. A controlled fragment series with a hundredfold repeated outlying key retained the same 100 bp center while the inferred width changed from 8.17 to 22.92 bp. Raw output is in repair/regression/log. The diameter guard applies to proposals. Separate proposals can still resolve to the same output key, and a polymerase change can be indistinguishable from a true neighbor.

The archived simulator is a separate diagnostic with more sequencing noise, concentrated timing and alternative outer coordinates. Its four-panel-per-schedule development subset passed 49/49 on the final solution in repair/legacy6. Earlier experiments in legacy_eval, legacy3, legacy4 and legacy5 exposed excessive phantom calls, then over-rejection of uncertain singleton lengths. The final gate preserves length uncertainty. This small check does not establish performance on the full archived simulator.

## Calibration, independence and reproducibility

The four primary acquisition schedules are wash, burst, crowd and reload. Three additional library preparations per schedule stress wide fragment dispersion, reduced capture, and coincident isoforms with neighboring UMIs. Each additional panel is a new stream. Within each schedule the 19 extra panels rotate among preparations, giving groups of 7, 6 and 6. The small-group limits prevent a complete failure on one preparation. The tighter combined limits bind across the entire suite. The scorer retains exact binary64 means, first within each block and then across blocks and schedules.

The first 76 development panels are Role B's original fixtures. The other 76 were drawn during calibration. The original independent verifier and pre-repair solution are in repair/before. The final oracle's separate measurements on the two blocks are in v6 and stress6. The first candidate release used combined schedule means divided by 0.748 and pooled means divided by 0.795. All three pilot validation runs passed but wash phantom headroom reached only 11.85% in one draw. The pilot measurements became calibration data. Their original controls, receipts, per-metric results, manifest and seeds are retained in repair/pilot.

The second calibration in repair/calibrate.py uses four equally weighted suites, including development. Each added ceiling takes the greater of the mean loss divided by 0.74 (schedule) or 0.795 (pooled) and the maximum loss divided by 0.82. The three subsequent variance checks passed, with one pooled spatial margin of 14.64%. They joined calibration. All three pairs, controls, limits and seed maps are in repair/variance. The third calibration in repair/safety.py bounds each new ceiling from below by the maximum corresponding loss in these three suites divided by 0.83. Both steps use six decimal places. Neither step changes the solution. The next three draws passed all 122 checks twice. The first showed 14.84% spatial and 11.63% lost representative margins under burst, plus 12.48% phantom margin for one wash preparation. These runs are retained in repair/stress.

The ten measured suites now form calibration data. With the five combined pooled ceilings fixed, repair/stabilize.py applied the same 0.83 divisor to the worst schedule losses over these suites. This changed only the two burst ceilings for spatial and lost representative. It also set a single multiplier for all twelve smaller preparation groups. The largest group loss divided by its schedule limit and by 0.83, rounded up to a multiple of 0.05, gave 1.6. These are explicitly calibrated development margins. The original thresholds were never relaxed.

The final release manifest in repair/freeze.sha256 predates one further independent draw. No code or threshold was changed after this draw. The unseen_tests directory differs from the release only in its two seed maps. Neither the development runs nor any of the calibration runs enter the unseen result. The tightest headroom per loss takes the minimum across its 22 limits. Positive headroom is 100 times one minus loss divided by limit. A large margin on a secondary safeguard is distinct from the tightest effective constraint. No margin is guaranteed on arbitrary future seeds.

Reproduction from repair uses build.sh, run.sh oracle with a fresh output directory name, and optionally the absolute path of unseen_tests. hold.py generates independent seed maps. check_release.py compares all original primary inputs to the frozen generator and checks public limit parity. The input counts for both suites are in repair/checked.log. The release uses root, the ARM64 compbio-gpu base, offline CPU execution, two CPUs, four thread settings of two, a 3 GiB manual Docker memory cap, and a 2688 MiB worker address-space limit. Each pair has identical unrounded metric records and an identical SHA-256 of all 608 output batches. Native Harbor jobs are recorded in repair/harbor. No accelerator is requested.

## Negative controls

The untouched starter emits no calls. The two-strand standalone decoder fails the fixed dispatch check. The decoupled implementation processes each interval independently. The strong competent control uses native alignment, splice and fragment evidence, catalog consensus, history and geometric vetoes. It fails family, lost representative and escape in all four combined schedules. The independent classical control uses Role B's quality-aware caller, catalog and history scoring, and compatible-insert clustering. All five are under a-controls. The additional archived winner was also rerun against the original independent suite in repair/blind/r1_winner and failed 11 of 36 checks.

## Verification

The slowest release oracle completed in 59.572 seconds, giving 9.74 times the inner deadline headroom and 10.07 times the outer budget. The dev image was removed after verification. See repair/cleanup.log.

| Docker pair | Checks per run | Seconds | Worker peak MiB | Reward |
| --- | --- | --- | --- | --- |
| dev | 122/122 | 49.079 / 59.572 | 35.21 | 1.0 × 2 |
| unseen | 122/122 | 53.696 / 56.027 | 35.07 | 1.0 × 2 |

| Harbor 0.28.0 | Passed | Seconds | Reward |
| --- | --- | --- | --- |
| Original oracle | 36/36 | 24.981 | 1.0 |
| Original nop | 21/36 | 17.264 | 0.0 |
| Release oracle | 122/122 | 53.836 | 1.0 |
| Release nop | 56/122 | 37.202 | 0.0 |

## Control discrimination

| Control | Passed | Seconds | Reward | Spatial | Family | Phantom | Lost rep | Escape |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 56/122 | 41.342 | 0.0 | 1.000000 | 1.000000 | 0.000000 | 1.000000 | 0.000000 |
| standalone_bypass | 1/2 | 0.117 | 0.0 | — | — | — | — | — |
| decoupled_or_static | 49/122 | 63.223 | 0.0 | 0.072787 | 0.175899 | 0.036102 | 0.211489 | 0.266217 |
| strong_competent_baseline | 89/122 | 64.24 | 0.0 | 0.008765 | 0.089976 | 0.029760 | 0.133506 | 0.335931 |
| independent_classical | 35/122 | 60.35 | 0.0 | 0.065048 | 0.157128 | 0.264635 | 0.168051 | 0.233058 |

| Combined schedule | Spatial | Family | Phantom | Lost rep | Escape |
| --- | --- | --- | --- | --- | --- |
| wash | 0.007045 pass | 0.062786 fail | 0.012537 pass | 0.092242 fail | 0.286928 fail |
| burst | 0.007569 pass | 0.068904 fail | 0.026037 pass | 0.107352 fail | 0.304427 fail |
| crowd | 0.011363 pass | 0.155441 fail | 0.037938 pass | 0.215783 fail | 0.435776 fail |
| reload | 0.009085 pass | 0.072773 fail | 0.042525 pass | 0.118647 fail | 0.316594 fail |

## Combined losses and headroom

| Combined loss | Spatial | Family | Phantom | Lost rep | Escape |
| --- | --- | --- | --- | --- | --- |
| Limit | 0.025273 | 0.065064 | 0.049892 | 0.089308 | 0.190587 |
| dev | 0.020152 | 0.053077 | 0.039256 | 0.072907 | 0.153682 |
| unseen | 0.019034 | 0.053235 | 0.039778 | 0.072519 | 0.155728 |

| Scope | Spatial | Family | Phantom | Lost rep | Escape |
| --- | --- | --- | --- | --- | --- |
| dev | 20.26% | 18.42% | 21.32% | 18.36% | 19.36% |
| unseen | 24.69% | 18.18% | 20.27% | 18.80% | 18.29% |

| Tightest per loss | Spatial | Family | Phantom | Lost rep | Escape |
| --- | --- | --- | --- | --- | --- |
| dev | 20.26% | 18.42% | 21.32% | 18.36% | 19.36% |
| unseen | 18.98% | 17.99% | 17.94% | 18.80% | 18.29% |

## All continuous checks

Each cell shows loss and headroom. Values in results.json are unrounded.

| Scope | Loss | Limit | dev | unseen |
| --- | --- | --- | --- | --- |
| wash | spatial | 0.041292 | 0.017629 (57.31%) | 0.017911 (56.62%) |
| wash | family | 0.050731 | 0.039394 (22.35%) | 0.039574 (21.99%) |
| wash | phantom | 0.15389 | 0.017431 (88.67%) | 0.024317 (84.20%) |
| wash | lost_rep | 0.111781 | 0.051720 (53.73%) | 0.054777 (51.00%) |
| wash | escape | 0.242333 | 0.116349 (51.99%) | 0.121547 (49.84%) |
| burst | spatial | 0.049437 | 0.019283 (61.00%) | 0.018471 (62.64%) |
| burst | family | 0.080865 | 0.046407 (42.61%) | 0.049018 (39.38%) |
| burst | phantom | 0.186274 | 0.037300 (79.98%) | 0.037540 (79.85%) |
| burst | lost_rep | 0.129025 | 0.066881 (48.16%) | 0.065500 (49.23%) |
| burst | escape | 0.270502 | 0.125522 (53.60%) | 0.148820 (44.98%) |
| crowd | spatial | 0.056416 | 0.023008 (59.22%) | 0.020833 (63.07%) |
| crowd | family | 0.098453 | 0.077821 (20.96%) | 0.072098 (26.77%) |
| crowd | phantom | 0.246057 | 0.051901 (78.91%) | 0.047851 (80.55%) |
| crowd | lost_rep | 0.175956 | 0.099668 (43.36%) | 0.092285 (47.55%) |
| crowd | escape | 0.364335 | 0.221134 (39.30%) | 0.214109 (41.23%) |
| reload | spatial | 0.054879 | 0.021400 (61.01%) | 0.016485 (69.96%) |
| reload | family | 0.071918 | 0.048844 (32.08%) | 0.047921 (33.37%) |
| reload | phantom | 0.197225 | 0.043258 (78.07%) | 0.055466 (71.88%) |
| reload | lost_rep | 0.137014 | 0.073398 (46.43%) | 0.063852 (53.40%) |
| reload | escape | 0.293798 | 0.144903 (50.68%) | 0.149432 (49.14%) |
| pooled | spatial | 0.049825 | 0.020330 (59.20%) | 0.018425 (63.02%) |
| pooled | family | 0.074474 | 0.053117 (28.68%) | 0.052153 (29.97%) |
| pooled | phantom | 0.193221 | 0.037473 (80.61%) | 0.041293 (78.63%) |
| pooled | lost_rep | 0.136578 | 0.072917 (46.61%) | 0.069103 (49.40%) |
| pooled | escape | 0.288795 | 0.151977 (47.38%) | 0.158477 (45.12%) |
| wash_prep0 | spatial | 0.0355376 | 0.018792 (47.12%) | 0.023328 (34.36%) |
| wash_prep0 | family | 0.0797808 | 0.046020 (42.32%) | 0.046932 (41.17%) |
| wash_prep0 | phantom | 0.0488864 | 0.026632 (45.52%) | 0.026653 (45.48%) |
| wash_prep0 | lost_rep | 0.11199680000000001 | 0.056735 (49.34%) | 0.056753 (49.33%) |
| wash_prep0 | escape | 0.2472304 | 0.116984 (52.68%) | 0.131277 (46.90%) |
| wash_prep1 | spatial | 0.0355376 | 0.013201 (62.85%) | 0.017413 (51.00%) |
| wash_prep1 | family | 0.0797808 | 0.033045 (58.58%) | 0.044554 (44.15%) |
| wash_prep1 | phantom | 0.0488864 | 0.025645 (47.54%) | 0.024293 (50.31%) |
| wash_prep1 | lost_rep | 0.11199680000000001 | 0.051707 (53.83%) | 0.053860 (51.91%) |
| wash_prep1 | escape | 0.2472304 | 0.120636 (51.21%) | 0.124803 (49.52%) |
| wash_prep2 | spatial | 0.0355376 | 0.016562 (53.39%) | 0.012616 (64.50%) |
| wash_prep2 | family | 0.0797808 | 0.035712 (55.24%) | 0.034356 (56.94%) |
| wash_prep2 | phantom | 0.0488864 | 0.017123 (64.97%) | 0.026406 (45.98%) |
| wash_prep2 | lost_rep | 0.11199680000000001 | 0.049176 (56.09%) | 0.042752 (61.83%) |
| wash_prep2 | escape | 0.2472304 | 0.103905 (57.97%) | 0.098563 (60.13%) |
| combined_wash | spatial | 0.022211 | 0.016976 (23.57%) | 0.017994 (18.98%) |
| combined_wash | family | 0.049863 | 0.039031 (21.72%) | 0.040892 (17.99%) |
| combined_wash | phantom | 0.030554 | 0.020374 (33.32%) | 0.025073 (17.94%) |
| combined_wash | lost_rep | 0.069998 | 0.052240 (25.37%) | 0.053097 (24.14%) |
| combined_wash | escape | 0.154519 | 0.115178 (25.46%) | 0.120225 (22.19%) |
| burst_prep0 | spatial | 0.0400816 | 0.020950 (47.73%) | 0.020595 (48.62%) |
| burst_prep0 | family | 0.10257920000000001 | 0.050157 (51.10%) | 0.051825 (49.48%) |
| burst_prep0 | phantom | 0.08556960000000001 | 0.038578 (54.92%) | 0.032729 (61.75%) |
| burst_prep0 | lost_rep | 0.137456 | 0.063218 (54.01%) | 0.080116 (41.71%) |
| burst_prep0 | escape | 0.29211040000000005 | 0.158536 (45.73%) | 0.127482 (56.36%) |
| burst_prep1 | spatial | 0.0400816 | 0.018521 (53.79%) | 0.019405 (51.59%) |
| burst_prep1 | family | 0.10257920000000001 | 0.053998 (47.36%) | 0.052284 (49.03%) |
| burst_prep1 | phantom | 0.08556960000000001 | 0.046554 (45.59%) | 0.048194 (43.68%) |
| burst_prep1 | lost_rep | 0.137456 | 0.049391 (64.07%) | 0.068604 (50.09%) |
| burst_prep1 | escape | 0.29211040000000005 | 0.140068 (52.05%) | 0.145165 (50.30%) |
| burst_prep2 | spatial | 0.0400816 | 0.017315 (56.80%) | 0.014753 (63.19%) |
| burst_prep2 | family | 0.10257920000000001 | 0.050220 (51.04%) | 0.036903 (64.02%) |
| burst_prep2 | phantom | 0.08556960000000001 | 0.056442 (34.04%) | 0.027623 (67.72%) |
| burst_prep2 | lost_rep | 0.137456 | 0.067926 (50.58%) | 0.059436 (56.76%) |
| burst_prep2 | escape | 0.29211040000000005 | 0.134156 (54.07%) | 0.125941 (56.89%) |
| combined_burst | spatial | 0.025051 | 0.019159 (23.52%) | 0.018423 (26.46%) |
| combined_burst | family | 0.064112 | 0.048898 (23.73%) | 0.048138 (24.92%) |
| combined_burst | phantom | 0.053481 | 0.042019 (21.43%) | 0.036770 (31.25%) |
| combined_burst | lost_rep | 0.08591 | 0.063610 (25.96%) | 0.067725 (21.17%) |
| combined_burst | escape | 0.182569 | 0.135264 (25.91%) | 0.140700 (22.93%) |
| crowd_prep0 | spatial | 0.0484944 | 0.023406 (51.74%) | 0.020157 (58.43%) |
| crowd_prep0 | family | 0.1574992 | 0.069545 (55.84%) | 0.065552 (58.38%) |
| crowd_prep0 | phantom | 0.1082816 | 0.042559 (60.70%) | 0.047840 (55.82%) |
| crowd_prep0 | lost_rep | 0.2099888 | 0.088377 (57.91%) | 0.106341 (49.36%) |
| crowd_prep0 | escape | 0.461496 | 0.230664 (50.02%) | 0.188092 (59.24%) |
| crowd_prep1 | spatial | 0.0484944 | 0.027447 (43.40%) | 0.019601 (59.58%) |
| crowd_prep1 | family | 0.1574992 | 0.080939 (48.61%) | 0.069606 (55.81%) |
| crowd_prep1 | phantom | 0.1082816 | 0.063578 (41.28%) | 0.067178 (37.96%) |
| crowd_prep1 | lost_rep | 0.2099888 | 0.128396 (38.86%) | 0.105190 (49.91%) |
| crowd_prep1 | escape | 0.461496 | 0.231214 (49.90%) | 0.221880 (51.92%) |
| crowd_prep2 | spatial | 0.0484944 | 0.022359 (53.89%) | 0.023097 (52.37%) |
| crowd_prep2 | family | 0.1574992 | 0.078051 (50.44%) | 0.087230 (44.62%) |
| crowd_prep2 | phantom | 0.1082816 | 0.037185 (65.66%) | 0.042962 (60.32%) |
| crowd_prep2 | lost_rep | 0.2099888 | 0.101246 (51.79%) | 0.110824 (47.22%) |
| crowd_prep2 | escape | 0.461496 | 0.215737 (53.25%) | 0.254611 (44.83%) |
| combined_crowd | spatial | 0.030309 | 0.023680 (21.87%) | 0.020872 (31.14%) |
| combined_crowd | family | 0.098437 | 0.076825 (21.96%) | 0.072888 (25.95%) |
| combined_crowd | phantom | 0.067676 | 0.049700 (26.56%) | 0.050129 (25.93%) |
| combined_crowd | lost_rep | 0.131243 | 0.102373 (22.00%) | 0.099839 (23.93%) |
| combined_crowd | escape | 0.288435 | 0.223629 (22.47%) | 0.216938 (24.79%) |
| reload_prep0 | spatial | 0.0441712 | 0.023238 (47.39%) | 0.019835 (55.09%) |
| reload_prep0 | family | 0.10590880000000001 | 0.043301 (59.11%) | 0.049708 (53.07%) |
| reload_prep0 | phantom | 0.1009584 | 0.041397 (59.00%) | 0.039015 (61.36%) |
| reload_prep0 | lost_rep | 0.1500864 | 0.074340 (50.47%) | 0.072079 (51.97%) |
| reload_prep0 | escape | 0.31173760000000006 | 0.144789 (53.55%) | 0.140435 (54.95%) |
| reload_prep1 | spatial | 0.0441712 | 0.017526 (60.32%) | 0.022966 (48.01%) |
| reload_prep1 | family | 0.10590880000000001 | 0.045523 (57.02%) | 0.061113 (42.30%) |
| reload_prep1 | phantom | 0.1009584 | 0.045070 (55.36%) | 0.045087 (55.34%) |
| reload_prep1 | lost_rep | 0.1500864 | 0.065285 (56.50%) | 0.089788 (40.18%) |
| reload_prep1 | escape | 0.31173760000000006 | 0.121183 (61.13%) | 0.160026 (48.67%) |
| reload_prep2 | spatial | 0.0441712 | 0.019280 (56.35%) | 0.021055 (52.33%) |
| reload_prep2 | family | 0.10590880000000001 | 0.050456 (52.36%) | 0.052286 (50.63%) |
| reload_prep2 | phantom | 0.1009584 | 0.054210 (46.30%) | 0.032318 (67.99%) |
| reload_prep2 | lost_rep | 0.1500864 | 0.080467 (46.39%) | 0.063543 (57.66%) |
| reload_prep2 | escape | 0.31173760000000006 | 0.141863 (54.49%) | 0.121568 (61.00%) |
| combined_reload | spatial | 0.027607 | 0.020792 (24.69%) | 0.018847 (31.73%) |
| combined_reload | family | 0.066193 | 0.047553 (28.16%) | 0.051022 (22.92%) |
| combined_reload | phantom | 0.063099 | 0.044931 (28.79%) | 0.047141 (25.29%) |
| combined_reload | lost_rep | 0.093804 | 0.073406 (21.74%) | 0.069414 (26.00%) |
| combined_reload | escape | 0.194836 | 0.140657 (27.81%) | 0.145048 (25.55%) |
| combined_pooled | spatial | 0.025273 | 0.020152 (20.26%) | 0.019034 (24.69%) |
| combined_pooled | family | 0.065064 | 0.053077 (18.42%) | 0.053235 (18.18%) |
| combined_pooled | phantom | 0.049892 | 0.039256 (21.32%) | 0.039778 (20.27%) |
| combined_pooled | lost_rep | 0.089308 | 0.072907 (18.36%) | 0.072519 (18.80%) |
| combined_pooled | escape | 0.190587 | 0.153682 (19.36%) | 0.155728 (18.29%) |
