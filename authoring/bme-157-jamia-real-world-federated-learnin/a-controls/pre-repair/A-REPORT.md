# Role A report for Round 1

## Disposition

Ready for independent Role B review of `bme-157-jamia-real-world-federated-learnin` on linux/arm64. The oracle passed both dev runs and both prospective cohorts, including a post-freeze test with two further enrollment waves. All five negative controls scored zero. The smallest and largest margins among the twelve cost limits across development and prospective calibration runs were 15.20% and 23.83%. Minimum measured runtime headroom was 6.54×.

## What changed

The platform keeps its immutable local backend and real NIfTI ingestion, round −2 pooling, shared initialization, encrypted training exchanges, stale and offline updates, FedDC, persisted crash recovery, export and the three clinical scenarios. The upstream paths and pinned sources remain recorded in PROVENANCE.md. The new respiratory deployment is a benchmark extension to that platform. It uses synthetic scaled CT phantoms. These scores and physical tolerances are engineering checks and do not establish clinical performance.

Six compound networks recombine the scanner, annotation, rare pathology and failure modes of the earlier fourteen profiles. They cover anisotropic scanner shift, high-noise class-asymmetric corruption, missing PE with a single labeled site, ingestion hazards with fragmented annotations and lag, corrupted labels during FedDC recovery, and simultaneous outages with stale rejoin and crash. The low-dose network has two enrollments to reduce sensitivity to a few PE examples. There are 122 test patients and 1098 irreversible phase commitments per dev run, plus independent callback replays. Prospective validation uses twice the enrollment and the same thresholds.

The verifier withholds test labels during inference. It audits a separately injected backend, checks native labels and affine, and requires direct replay of every held-out FL_leave_out mask in both scenarios from the exported checkpoint. Independent MONAI evaluation measures overlap, surface agreement, physical boundary distance and volume loss. The current-to-reference pull field transports committed masks through nine sparse respiratory phases and determines the CT reconstruction, local expansion, endpoint error and accumulated class occupancy. Paired points link neighboring phases. Some acquisitions have no image planes. The six independent costs each have pooled and worst-network limits. Clinical ranks remain a required unit contract and an independently recomputed diagnostic. Rank is excluded from cost gates to remove incentives to degrade competing methods.

A separate process with single-threaded BLAS forks a fresh callback for each input packet. It transmits numeric arrays and at most 4096 bytes of state. The caller commits and scores the result before generating the next packet. Read-only inputs, exact restart replays, bounded finite fields and positive discrete Jacobians apply across the entire lattice. The smallest positive-run determinant was 0.704625. Largest restart was 312 bytes. This enforces causal delivery and process-local restart semantics. The same-container harness assumes compliant use of the operating system and cannot prevent malicious OS-level interference.

## Reference and counterexamples

The reference uses native-grid physical features, a bilateral posterior-fluid prior, class-specific robust federation with partial-label losses and local specialization. On each phase it composes robust interval landmark estimates and fits the sparse CT with nuisance gain and shading. Regularized nonrigid updates carry the running map through gaps. The three motion costs and the cumulative occupancy all use this one field.

Round 0 trial `iD92ZVm` was reconstructed from its recorded edits. See `a-controls/r0_winner/README.md`. The archived Docker replay passed 28/28. Every case matched the successful Harbor verifier JSON after dropping timing and peak memory. The archived environment and verifier are unchanged. The same installer runs the new starter, whose additional deployment callback defaults to breath hold. Checkpoint linking and encrypted federation succeed. The six networks fail on measured motion and occupancy. The replay passed both static cost limits. Its pooled pathology endpoint error was 1.55938 mm against the 0.0875 mm ceiling.

The strong control receives the full improved static oracle, carries robust nonlinear landmark state and corrects translation by robust image alignment with an independent scanner fit. The decoupled control performs the full nonlinear image fit frame by frame using a breath-hold prior for interval displacements. The bypass pools training cases centrally, exports a trained model and runs the respiratory solution. The empty control installs no changes.

| Run | Reward | Checks | Networks passed | Seconds | Overlap | Safety | Occupancy | EPE | Log J | HU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 20/20 | 6/6 | 128.33 | 0.07410 | 0.17439 | 0.07539 | 0.07017 | 0.01219 | 21.61735 |
| repeat | 1.0 | 20/20 | 6/6 | 126.24 | 0.07410 | 0.17439 | 0.07539 | 0.07017 | 0.01219 | 21.61735 |
| validation | 1.0 | 20/20 | 6/6 | 167.02 | 0.07098 | 0.17096 | 0.07283 | 0.06818 | 0.01223 | 21.49170 |
| blind | 1.0 | 20/20 | 6/6 | 183.52 | 0.07309 | 0.17473 | 0.07480 | 0.06980 | 0.01229 | 21.14601 |
| r0_winner | 0.0 | 10/20 | 0/6 | 94.40 | 0.06746 | 0.16364 | 0.32293 | 1.55938 | 0.04743 | 245.16779 |
| strong_competent_baseline | 0.0 | 10/20 | 0/6 | 132.91 | 0.07410 | 0.17439 | 0.09698 | 0.24939 | 0.03366 | 80.87544 |
| decoupled_or_static | 0.0 | 10/20 | 0/6 | 127.44 | 0.07410 | 0.17439 | 0.11782 | 0.71096 | 0.04887 | 91.74198 |
| standalone_bypass | 0.0 | 14/20 | 0/6 | 141.50 | 0.07243 | 0.16154 | 0.07567 | 0.07017 | 0.01219 | 21.61735 |
| nop | 0.0 | 3/20 | 0/6 | 93.71 | 0.99459 | 0.96571 | 0.99641 | 1.58225 | 0.04860 | 247.31168 |

## Cost margins

All twelve comparisons use raw, unrounded error costs. Margin is `100 × (1 − cost / limit)`. The worst-network value is the maximum across all six networks. Limits on the measured costs are distinct from exact conformance checks, privacy caps, orientation constraints and runtime or memory budgets.

| Cost | Aggregation | Limit | Dev | Margin | Prospective calibration | Margin | Blind | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Overlap | pooled | 0.0915 | 0.074096 | 19.02% | 0.070980 | 22.43% | 0.073090 | 20.12% |
| Overlap | maximum | 0.1592 | 0.121259 | 23.83% | 0.135003 | 15.20% | 0.127620 | 19.84% |
| Boundary and volume | pooled | 0.2227 | 0.174395 | 21.69% | 0.170960 | 23.23% | 0.174731 | 21.54% |
| Boundary and volume | maximum | 0.346 | 0.279990 | 19.08% | 0.291285 | 15.81% | 0.280111 | 19.04% |
| Cumulative occupancy | pooled | 0.0918 | 0.075395 | 17.87% | 0.072829 | 20.67% | 0.074798 | 18.52% |
| Cumulative occupancy | maximum | 0.141 | 0.108883 | 22.78% | 0.118829 | 15.72% | 0.115498 | 18.09% |
| Pathology EPE (mm) | pooled | 0.0875 | 0.070172 | 19.80% | 0.068175 | 22.09% | 0.069804 | 20.22% |
| Pathology EPE (mm) | maximum | 0.098 | 0.079817 | 18.55% | 0.075635 | 22.82% | 0.078457 | 19.94% |
| Log volume change | pooled | 0.0152 | 0.012191 | 19.80% | 0.012225 | 19.57% | 0.012287 | 19.16% |
| Log volume change | maximum | 0.0173 | 0.013700 | 20.81% | 0.013878 | 19.78% | 0.014186 | 18.00% |
| Unseen HU RMSE | pooled | 26.9 | 21.617351 | 19.64% | 21.491703 | 20.11% | 21.146005 | 21.39% |
| Unseen HU RMSE | maximum | 33 | 26.377816 | 20.07% | 26.236320 | 20.50% | 25.383129 | 23.08% |

Two prospective pilots (761039 and 31057) highlighted sensitivity to the number of held-out readings per patient and small enrollment. They were used for calibration. The final contract assigns each patient-class one vote split between the two readings of each held-out scan. It retains the full physical FN penalties before normalization. We increased validation enrollment to estimate each of the six network means over more subjects. No patient or network was selected by outcome. The prospective calibration run (offset 271828) contains two new, independent waves at every site, 244 previously unseen CTs and 2196 phase commitments. The model, cohort seeds, scoring functions and all six pooled limits were frozen before drawing these subjects. The model passed all 20 checks on first exposure. The per-network ceilings for overlap, boundary and volume, occupancy and endpoint error were then calibrated against the two measured populations to meet the requested margin band. Both cohorts were rerun with those same final limits. Thus the prospective cohort was unseen by the model and informed the final numerical ceilings. See `a-controls/pilots/locked_model/` for first-exposure results. The audit compares every cost and phase hash before and after calibration. This tests prospective deployment of the same federation. It does not estimate variability across retrained networks with different training cohorts. Earlier development experiments used regenerated training cohorts and identified sensitivity to incomplete labels. Calibration runs are kept separate from the frozen evidence.

After freezing the complete task and checking the original matrix, we ran an additional blind deployment at offset 161803. This draws another 244 synthetic CTs and independent respiratory acquisitions. The task inputs, population rules and thresholds were unchanged throughout this test. It scored 1.0 in 183.52 seconds. The blind margins ranged from 18.00% to 23.08%. See `a-controls/blind_evidence.json` for all twelve measurements.

Both dev runs reproduce the full clinical metrics, ranks, phase hashes and costs exactly. The internal repeat compares 95 masks with 0 mismatches. The maximum measured positive-run RSS budget consumption was 2.1215 GiB. The CPU-only verification budget increased from 720 to 1200 seconds to include isolated respiratory processing and full export replay under shared host load. The slowest positive run has 6.54× headroom under the current budget and 3.92× under the earlier budget. Each reported time comes from a complete verification inside a two-CPU, 4 GiB, offline Docker container. Oracle installation consists of local source writes. Agent timeout remains 3600 seconds.

## Deployment failure details

| Control | Network | Violations or candidate exception |
|---|---|---|
| r0_winner | network_1 | occupancy, epe, strain, hu |
| r0_winner | network_2 | occupancy, epe, strain, hu |
| r0_winner | network_3 | occupancy, epe, strain, hu |
| r0_winner | network_4 | occupancy, epe, strain, hu |
| r0_winner | network_5 | occupancy, epe, strain, hu |
| r0_winner | network_6 | occupancy, epe, strain, hu |
| strong_competent_baseline | network_1 | epe, strain, hu |
| strong_competent_baseline | network_2 | epe, strain, hu |
| strong_competent_baseline | network_3 | epe, strain, hu |
| strong_competent_baseline | network_4 | epe, strain, hu |
| strong_competent_baseline | network_5 | epe, strain, hu |
| strong_competent_baseline | network_6 | epe, strain, hu |
| decoupled_or_static | network_1 | epe, strain, hu |
| decoupled_or_static | network_2 | occupancy, epe, strain, hu |
| decoupled_or_static | network_3 | epe, strain, hu |
| decoupled_or_static | network_4 | epe, strain, hu |
| decoupled_or_static | network_5 | epe, strain, hu |
| decoupled_or_static | network_6 | epe, strain, hu |
| standalone_bypass | network_1 | encrypted, rounds, fingerprint |
| standalone_bypass | network_2 | encrypted, rounds, fingerprint |
| standalone_bypass | network_3 | encrypted, rounds, fingerprint |
| standalone_bypass | network_4 | encrypted, rounds, fingerprint |
| standalone_bypass | network_5 | encrypted, rounds, recovery, fingerprint |
| standalone_bypass | network_6 | encrypted, rounds, recovery, fingerprint |
| nop | network_1 | overlap, safety, occupancy, epe, strain, hu, fingerprint |
| nop | network_2 | overlap, safety, occupancy, epe, strain, hu, fingerprint |
| nop | network_3 | overlap, safety, occupancy, epe, strain, hu, fingerprint |
| nop | network_4 | File train_raw/SITE_1_bad_corrupt_ct/ct/image.nii.gz is not a gzip file |
| nop | network_5 | overlap, safety, occupancy, epe, strain, hu, fingerprint |
| nop | network_6 | operands could not be broadcast together with shapes (17,24,24) (15,22,22)  |

## Reproduction and review

From `a-controls/`, `bash reproduce_all.sh` rebuilds the tagged ARM64 task, executes the archived winner, the minimal smoke, the four positive runs and the five controls, checks evidence and removes the image. `python3 -B verify_evidence.py` checks retained evidence without Docker. The logs are in `results/<run>/` with exact machine-readable costs and diagnostics under `verifier/results.json`. The public manifest is in PUBLIC-HANDOFF.md. The task-side tests are the executable Role A candidate verifier for independent review. The earlier B and C documents describe Round 0. The repaired JSON scalar conversion and ensemble membership behavior remain in place.
