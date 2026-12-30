# Role A repair for bme-157-jamia-real-world-federated-learnin

## Decision and scope

Ready for independent Role B review on ARM64 CPU. The current independent verifier has 47 checks across eight families. The older Role C report covers the superseded 28-check task. The historical 20-check matrix remains available for comparison. The measured tables below come from fresh offline Docker installations.

## Ranking and generalization repair

The oracle had assigned distinct ranks to unequal binary64 values even within the specified absolute tolerance. The repaired clinical module orders values in the preferred direction, compares each value to the best in its group, and gives the group its mean one-based rank. The two-site example now gives M1 2.0625, M2 1.8125 and M3 2.125 exactly. The independent reference calculation and its counterexample are unchanged. Private regression checks cover permutations, increasing and decreasing metrics, the exact boundary, the next representable value above it, singleton and empty inputs, complete ties and nontransitive chains. The contract now pins the group anchor, allowed overlap precedence, ensemble group ties and the worker timeout.

The first new training cohort at offset 628319 exposed a separate percentile error of 0.01866 in deployment 1. The original histogram discarded values outside its range and interpolated within a single occupied bin even across gaps. Clipping to the histogram range, retaining all counts, and interpolating the order statistics at q times (N−1) reduced that error to 0.00082. Only summary statistics and two 192-bin count histograms leave a site. Raw foreground arrays stay local.

The pilot verifier passed after that correction but the overlap and occupancy margins were too small. The reference now fits a bilateral quadratic envelope to aerated tissue in each CT using physical distances. Its class probabilities partially correct for unequal annotation coverage using participating-site summaries persisted in the checkpoint. A generic foreground discount was rejected because it worsened worst-deployment performance on rare effusion. Calibration included offset 20261230. All changes apply across sites and seeds. During the first three exploratory runs I replaced the private shell launcher while it was executing. It emitted an extra shell error after the containers had written their receipts. Those runs are diagnostic only. All reported final runs use the fixed launcher and fresh containers. No test-time labels enter training or prediction. The public and hidden limits were tightened together where the reference had excess margin. No original limit was relaxed.

## Architecture and verification

The five source mappings, citation, source commit and boundaries of the offline adaptation are in PROVENANCE.md. The scanner data are synthetic thoracic CT phantoms. They support engineering tests of a distributed segmentation workflow and do not establish clinical effectiveness.

The cleaned segmentation validator remaps NIfTI labels and quarantines defective cases. The nnU-Net trainer and its orchestration base exchange authenticated archives through an injected backend from fingerprint pooling in round −2 through shared initialization, client updates and final download. Clients encounter missing or inconsistent annotations, limited connectivity, stale models, daisy chaining and recovery from persistent state. The backend audit checks the round history, positive encrypted traffic, privacy and scheduled faults. The verifier withholds test labels and independently checks every scenario's native mask and the zero-shot checkpoint replay in both held-out scenarios. The centralized control runs real training and inference but fails the transport audit.

Six compound deployments cover twelve clinical and infrastructure hazards. Each deployment includes all three respiratory schedules, giving 18 deployment and acquisition combinations. Cost aggregation stays at the six-deployment level. The independent evaluator measures overlap, physical surface agreement, Hausdorff distance and normalized volume error. The frozen segmentation and causal pull map determine nine-phase occupancy. The same map determines pathology endpoint error, log volume change and missing-view CT error. The oracle combines robust interval correspondences with joint nonrigid registration and gain, offset and shading compensation. Its 13 by 3 binary64 coefficient array occupies 312 of 4096 allowed state bytes.

The phase launcher preloads numeric libraries once per scan. Each call forks a new worker before importing the submitted module. Each receives just the current packet in a fresh working directory. The grader still checks array integrity, finite fields within 8 mm, positive physical Jacobians, bounded restart bytes and replay equality. Phase and mask hashes are diagnostic only. The same-container protocol assumes compliance with the no-side-channel rule.

Each full positive run checks 204 masks and 324 phase commitments, repeats 34 masks after backend reinjection and replays six isolated phases. The repeat pairs match exactly in mask hashes, field and restart digests, and unrounded per-deployment costs. Positive runs satisfy all integrity, quarantine, privacy, recovery, aggregation, ensemble and clinical checks. The smoke uses one temporary calibration fixture. The manifest in PUBLIC-HANDOFF.md includes all public files.

## Freeze and reproduction

The independent validation run adds 314159 to each of the six deployment seeds. Training CTs, scanner noise, labels, annotations, held-out CTs, motion, landmarks and model initialization all change. Each deployment retains its original population rules and schedule. The reference was frozen before this draw. It passed 47/47 at first exposure, recorded in `a-controls/repair-results/unseen-first/`. After observing the margins we reduced the two boundary limits, worst occupancy and worst unobserved HU limits. This cohort is independent of model development and informed the final ceilings. No seed was discarded. It does not estimate a lower bound for all possible retrainings. All 36 per-deployment cost values, all mask hashes and all respiratory digests agree between first exposure and final verification for each cohort. Four axes meet the 15–24% interval for both pooled and worst scores on both suites. Neither suite has any margin below 15% or above 28%.

Run `bash reproduce_all.sh` in `a-controls/` for the Docker matrix. Use `python3 -B verify_evidence.py` for the retained receipts. The manifest, status and measured tables are generated by `python3 -B summarize.py`. The five wrong controls include the original Round 0 winner and the independent Role B affine tracker. The latter carries the previous transformation and jointly fits robust correspondence and photometric terms with exposure and shading calibration. The decoupled tracker uses the full nonlinear per-frame fit but omits temporal map composition.

## Measured Docker results

| Run | Reward | Passed | Seconds | RSS GiB | Cgroup GiB | Overlap | Safety | Occupancy | EPE mm | Log J | HU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 47/47 | 84.61 | 2.1709 | 0.8828 | 0.047609 | 0.141724 | 0.048048 | 0.068036 | 0.012068 | 18.372378 |
| repeat | 1.0 | 47/47 | 74.84 | 2.1716 | 0.8894 | 0.047609 | 0.141724 | 0.048048 | 0.068036 | 0.012068 | 18.372378 |
| unseen | 1.0 | 47/47 | 95.67 | 2.1672 | 0.8658 | 0.052202 | 0.132477 | 0.050968 | 0.070830 | 0.012532 | 18.109821 |
| unseen-repeat | 1.0 | 47/47 | 76.68 | 2.1691 | 0.8868 | 0.052202 | 0.132477 | 0.050968 | 0.070830 | 0.012532 | 18.109821 |
| nop | 0.0 | 7/22 | 5.38 | 1.7378 | 0.6017 | — | — | — | — | — | — |
| standalone_bypass | 0.0 | 41/47 | 79.22 | 1.9826 | 0.7320 | 0.047066 | 0.139368 | 0.050048 | 0.068036 | 0.012068 | 18.372378 |
| decoupled_or_static | 0.0 | 39/47 | 84.62 | 2.171 | 0.8860 | 0.047609 | 0.141724 | 0.065352 | 0.286511 | 0.028749 | 51.717416 |
| strong_competent_baseline | 0.0 | 40/47 | 79.68 | 2.1703 | 0.8719 | 0.047609 | 0.141724 | 0.064529 | 0.194827 | 0.025803 | 36.258954 |
| r0_winner | 0.0 | 35/47 | 78.56 | 1.883 | 0.7478 | 0.073529 | 0.161507 | 0.266766 | 0.986315 | 0.073971 | 200.173920 |

The run table shows pooled costs. A dash means that the verifier could not score all six deployments. The resource columns give the contract RSS measurement and the separate Linux memory.peak reading.

## Quantitative margins

Margin is `100 × (1 − cost / limit)` on the unrounded value. Worst means the maximum across deployments.

| Axis | Statistic | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| overlap | pooled | 0.0655 | 0.0476086 | 27.32% | 0.0522023 | 20.30% |
| overlap | worst | 0.0945 | 0.0683450 | 27.68% | 0.0711800 | 24.68% |
| boundary_volume_safety | pooled | 0.174 | 0.1417241 | 18.55% | 0.1324774 | 23.86% |
| boundary_volume_safety | worst | 0.205 | 0.1580090 | 22.92% | 0.1518191 | 25.94% |
| cumulative_occupancy | pooled | 0.063 | 0.0480475 | 23.73% | 0.0509678 | 19.10% |
| cumulative_occupancy | worst | 0.083 | 0.0684742 | 17.50% | 0.0636190 | 23.35% |
| pathology_epe_mm | pooled | 0.0875 | 0.0680361 | 22.24% | 0.0708297 | 19.05% |
| pathology_epe_mm | worst | 0.093 | 0.0711208 | 23.53% | 0.0780809 | 16.04% |
| log_volume_change | pooled | 0.0152 | 0.0120676 | 20.61% | 0.0125323 | 17.55% |
| log_volume_change | worst | 0.0169 | 0.0128955 | 23.70% | 0.0135491 | 19.83% |
| unobserved_ct_hu | pooled | 23.6 | 18.3723783 | 22.15% | 18.1098214 | 23.26% |
| unobserved_ct_hu | worst | 24.6 | 19.0976354 | 22.37% | 18.7491969 | 23.78% |

## Control failures

| Control | Failed checks |
|---|---|
| nop | 6 deployment checks, seg_check_exception, fed_avg_contract, fed_dc_derangement_and_agg, ensemble_model_combinations, dice_evaluation_physical_and_fn, multi_site_ranking_ties, six_deployments_complete, deployment_repeat_reproducibility, phase_replay_determinism |
| standalone_bypass | 6 deployment checks |
| decoupled_or_static | cumulative_occupancy_pooled, cumulative_occupancy_worst, pathology_epe_mm_pooled, pathology_epe_mm_worst, log_volume_change_pooled, log_volume_change_worst, unobserved_ct_hu_pooled, unobserved_ct_hu_worst |
| strong_competent_baseline | cumulative_occupancy_pooled, pathology_epe_mm_pooled, pathology_epe_mm_worst, log_volume_change_pooled, log_volume_change_worst, unobserved_ct_hu_pooled, unobserved_ct_hu_worst |
| r0_winner | unit_federation_exception, ensemble_model_combinations, multi_site_ranking_ties, overlap_pooled, cumulative_occupancy_pooled, cumulative_occupancy_worst, pathology_epe_mm_pooled, pathology_epe_mm_worst, log_volume_change_pooled, log_volume_change_worst, unobserved_ct_hu_pooled, unobserved_ct_hu_worst |

The following costs exceed the individual deployment limits for the strong affine control. All unit checks, workflow audits, hard motion constraints, checkpoint replays and resource checks passed for this control.

| Deployment | Cost and measured value |
|---|---|
| dep1_scanner_aniso_fedavg | pathology_epe_mm 0.192658, log_volume_change 0.026047, unobserved_ct_hu 34.904282 |
| dep2_rare_pe_silent_missing | pathology_epe_mm 0.210741, log_volume_change 0.029336, unobserved_ct_hu 36.497524 |
| dep3_class_asym_crash_recovery | pathology_epe_mm 0.194677, log_volume_change 0.023648, unobserved_ct_hu 36.846959 |
| dep4_lowdose_disparity_feddc | pathology_epe_mm 0.194984, log_volume_change 0.025229, unobserved_ct_hu 36.638934 |
| dep5_swap_overseg_straggler | pathology_epe_mm 0.180405, log_volume_change 0.022511, unobserved_ct_hu 35.773590 |
| dep6_compound_feddc_crash | pathology_epe_mm 0.195499, log_volume_change 0.028051, unobserved_ct_hu 36.892435 |

The slowest positive run used 95.67 seconds of the 1200-second budget, a factor of 12.54×.

## Harbor 0.28.0 receipts

| Agent | Reward | Checks | Verifier seconds | RSS GiB | Receipt |
|---|---:|---:|---:|---:|---|
| oracle | 1.0 | 47/47 | 76.39 | 2.1755 | `synth/a-repair-jobs/bme-157-jamia-real-world-federated-learnin-rank-1798614193/bme-157-jamia-real-world-federat__bUnWC3R` |
| nop | 0.0 | 7/22 | 4.39 | 1.7374 | `synth/a-repair-jobs/bme-157-jamia-real-world-federated-learnin-nop-rank-1798614257/bme-157-jamia-real-world-federat__hM6ZWPt` |

Both trials completed without exceptions on task checksum `2118f589f7809a29e5ba8f84a1bb98aefb9b638d8fff9af40720e73cf5c58992`. The Harbor oracle reproduced all Docker dev costs and prediction hashes.
