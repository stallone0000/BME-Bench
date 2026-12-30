# Round 2 engineering report

## What changed

The task is one inference trajectory on a partially mapped tissue section. The immutable eight-step coordinate sampler, masked centering, schedule and reverse mean still run on each section. The public section encoder and coordinate denoiser keep their original hooks. The pinned source and extraction record are in PROVENANCE.md. The audit compares all 3,780 hidden coordinate and cell-class rows to the upstream example, checks its 22 classes and MIT notice, and verifies the public hashes and threshold table. The new measurement laws are benchmark simulations. They carry no claim of clinical validity or measured performance of the published system.

The former winning solution used full panel covariance, estimated shears, shared avidity, spill and label depletion, then inverted two displaced maps by canceling a common slip. The new second wash introduces an independent disturbance W. Even with exact shears and positions, the old two-map cancellation yields R + W/(1+k). Recovery contains a different mixture of both displacements and is observed only after P₂. The molecular panel, broad and recoil maps, and recovery counts therefore constrain a common material map across three washes. Earlier aims permanently affect later yield. Residual pre-spill pair signal survives each wash, then passes through a different barcode map and saturating detector. An independent optical reporter provides only one wrapped spatial projection per query and pass. It cannot supply two coordinates by itself.

The parent controls the hidden material geometry, independent random streams, label reservoir and signal memory. It draws observations only after receiving the corresponding P₈, P₅ or P₂ map, then verifies these commitments against the trajectory. The worker uses the five staged model files in isolated Python and returns numeric results over a separate pipe. Replay checks cover repeatability, class and lane renaming, independent within-set reversal with recorded measurements, and three one-stream count perturbations with optical observations held fixed. The worker checks section and capture digests, output types, bounds, Torch threads and child processes. The model and grader share a container. This checks ordinary interface compliance and does not constitute a hostile-code sandbox.

The reference conditions the mixed panel on anchors, refines all queries under the joint covariance and checks alternative spatial modes. A full Fisher matrix carries molecular constraints into the sequential updates. Each exposure adds displaced coordinates and shear coefficients. The fit differentiates through inverse shears, the two-slip motion equations, shared avidity, illumination, reservoir depletion and pre-spill memory. It uses a weak optical term during initialization and then the calibrated quadrature likelihood. Earlier latent coordinates can be refined, while physical aims remain fixed. The last denoising return accounts for the residual noisy sampler state. The numerical probe checks 90 directional derivatives across the six profiles and three capture counts. It uses central differences and scales each discrepancy by the larger of one and the analytic directional derivative magnitude. A separate private probe reconstructs the pair probabilities from upper-triangle distances and computes optical quadratures using complex exponentials. It verifies all six profiles at three consecutive exposures, including signal memory, normalized spill and nonnegative label inventory.

## Evaluation design and calibration

The initial six groups of 40 gave an overly variable estimate of per-group error. The first holdout passed the binary score but its contact margins spanned 14.37% to 29.12%. The original pilot, calibration and holdout logs remain under evidence/r2, with the provisional tests and contract in pre/. These draws became development evidence. No failed run was counted as fresh validation.

The revised cohort design keeps 240 scored sections plus eight replay executions. The first program splits 60 sections evenly between anisotropic tag voids and missing class or lane coverage. The second has 60 heavy barcode spill sections. The third has 60 low-bin high-background sections. The fourth splits 60 high-recoil sections evenly between the high-shear and joint spill/depletion profiles. Each program has one ceiling per error. Pooled limits are strictly below the means of the corresponding program ceilings. The 25 tests use unrounded errors. Relative headroom is 100 × (1 − error / ceiling). Calibration targets the center of the requested band using the four development batches, weighted equally by profile within each program. There is no score floor or run-dependent limit.

The intermediate four-program suite also passed but its validation draw at offset 28188993 had 13.69% contact headroom in the high-recoil program. Those logs are under evidence/r2/final. Moving only the high-recoil contact limit from 0.0323 to 0.0330 produced a 25.64% margin at offset 39734675. This second intermediate run is in evidence/r2/release. Both offsets are included in calibration. To avoid tracking single-draw fluctuations, the intermediate limit was the mean high-recoil contact loss over all six development batches divided by 0.805 and rounded to five decimals. That gives 0.03239. See calibration.log for the calculation. The score still uses the same eight neighbors and a single fixed threshold, with no seed-specific adjustment. The estimator, observation law and counts of sections and replays are unchanged.

The intermediate draws illustrate sampling variation, so a universal 15–24% margin on arbitrary future cohorts cannot be inferred. A subsequent development round at offset 41769788 (evidence/r2/locked) passed all checks but had 14.31% saturation contact margin, so the saturation contact limit moved from 0.0370 to 0.0375.

The next development draw at offset 53417276 (evidence/r2/verified) scored 1.0 with 14.936% headroom on tag-deficit recoil. The corresponding limit changed from 0.00593 to 0.00597.

On two consecutive independent batches (offsets 63008075 and 76002730 in evidence/r2/r2), only barcode-spill contact loss showed excess margin at 26.83% and 24.04% respectively. Both batches scored 1.0. The ceiling was tightened from 0.0347 to 0.0333. These two draws are therefore calibration data for the delivered thresholds. No optimization parameter, random generator, group membership, replication count or measurement changed. All earlier draws are considered calibration.

The subsequent batch at offset 89564599 (evidence/r2/handoff) scored 1.0 with 14.858% pooled illumination and 14.938% high-recoil contact headroom. The corresponding limits were set to 0.185 and 0.03255. This batch became the last calibration set. A retrospective comparison applies the delivered ceilings to all seven earlier four-program batches. Five meet the entire target band. The two earliest batches have high-recoil contact headrooms of 14.35% and 24.61%, respectively. This spread is included to distinguish sample variability from reward failures. See retrospective.log.

The resulting public table and verifier remain fixed across validation and repeats. The release hashes were recorded before drawing the independent offset 91274113. Only evidence/r2/acceptance is authoritative for this handoff.

## Release oracle

Concurrent pre-release verification without core affinity under heavy shared load took 153.616 s on development and 168.534 s on validation. This was below 4× time headroom. A shorter optimization trial ran in 81.955 s but failed reference localization in the barcode-spill program. The full solver is retained. The private Docker wrapper restricts scheduling to the ten higher-frequency cores on this host, with the same aggregate two-CPU quota and a single numerical thread per worker. This affinity is an authoring measurement choice. The task itself has no CPU affinity constraint. Timing is host-load dependent.

The four runs below use the same image and verifier. The validation runs change only the seed offset in a container-local copy. It affects section draws, all three capture streams and replays. Each repeat exactly reproduced the full-precision scores and replay comparisons. The minimum runtime factor is 6.38× against the stricter 570 s internal budget. The outer verifier timeout is 600 s.

| Run | Checks | Reward | Wall s | Peak combined MiB | Smallest margin | Largest margin |
|---|---:|---:|---:|---:|---:|---:|
| dev | 41/41 | 1.0 | 89.360 | 602.09 | 16.31% | 22.27% |
| dev-repeat | 41/41 | 1.0 | 83.982 | 602.99 | 16.31% | 22.27% |
| holdout | 41/41 | 1.0 | 87.193 | 603.00 | 16.12% | 23.82% |
| holdout-repeat | 41/41 | 1.0 | 83.587 | 603.68 | 16.12% | 23.82% |

| Program | Error | Ceiling | Dev | Margin | Validation | Margin |
|---|---|---:|---:|---:|---:|---:|
| R1_tag_deficit | illumination_loss | 0.188 | 0.15044744 | 19.97% | 0.15155876 | 19.38% |
| R1_tag_deficit | broad_tracking | 0.0065 | 0.00525227 | 19.20% | 0.00519745 | 20.04% |
| R1_tag_deficit | recoil_tracking | 0.00597 | 0.00464985 | 22.11% | 0.00465733 | 21.99% |
| R1_tag_deficit | reference_localization | 0.00362 | 0.00287421 | 20.60% | 0.00275781 | 23.82% |
| R1_tag_deficit | contact_loss | 0.0365 | 0.02914265 | 20.16% | 0.02846463 | 22.01% |
| R2_barcode_spill | illumination_loss | 0.189 | 0.15816649 | 16.31% | 0.15155838 | 19.81% |
| R2_barcode_spill | broad_tracking | 0.00715 | 0.00592186 | 17.18% | 0.00581752 | 18.64% |
| R2_barcode_spill | recoil_tracking | 0.00542 | 0.00432483 | 20.21% | 0.00432150 | 20.27% |
| R2_barcode_spill | reference_localization | 0.00332 | 0.00265488 | 20.03% | 0.00273789 | 17.53% |
| R2_barcode_spill | contact_loss | 0.0333 | 0.02675904 | 19.64% | 0.02722970 | 18.23% |
| R3_saturation | illumination_loss | 0.184 | 0.14302407 | 22.27% | 0.15163234 | 17.59% |
| R3_saturation | broad_tracking | 0.00697 | 0.00549288 | 21.19% | 0.00567821 | 18.53% |
| R3_saturation | recoil_tracking | 0.0066 | 0.00527038 | 20.15% | 0.00529620 | 19.75% |
| R3_saturation | reference_localization | 0.0037 | 0.00288065 | 22.14% | 0.00303869 | 17.87% |
| R3_saturation | contact_loss | 0.0375 | 0.02936695 | 21.69% | 0.03145543 | 16.12% |
| R4_large_recoil | illumination_loss | 0.188 | 0.14771631 | 21.43% | 0.15266819 | 18.79% |
| R4_large_recoil | broad_tracking | 0.00643 | 0.00510210 | 20.65% | 0.00519330 | 19.23% |
| R4_large_recoil | recoil_tracking | 0.00452 | 0.00359266 | 20.52% | 0.00366365 | 18.95% |
| R4_large_recoil | reference_localization | 0.0031 | 0.00246932 | 20.34% | 0.00245139 | 20.92% |
| R4_large_recoil | contact_loss | 0.03255 | 0.02595009 | 20.28% | 0.02694393 | 17.22% |
| pooled_metrics | illumination_loss | 0.185 | 0.14983858 | 19.01% | 0.15185442 | 17.92% |
| pooled_metrics | broad_tracking | 0.00665 | 0.00544228 | 18.16% | 0.00547162 | 17.72% |
| pooled_metrics | recoil_tracking | 0.0055 | 0.00445943 | 18.92% | 0.00448467 | 18.46% |
| pooled_metrics | reference_localization | 0.00335 | 0.00271976 | 18.81% | 0.00274644 | 18.02% |
| pooled_metrics | contact_loss | 0.0342 | 0.02780468 | 18.70% | 0.02852342 | 16.60% |

## Adversarial controls

* The winner is a reconstruction of the two edited modules from the actual Harbor session in bme-sol-bme-195-naturemethod-tis-r1-a1-1798625747, trial suffix KLNhQtU. The extraction took the model writes from completed commands 4, 5, 9, 10, 11, 14 and 18. It omitted scratch scripts and test invocations. The private trace_winner.py compares those commands with a-controls/r1_winner/reproduce.sh, rebuilds both files in a temporary directory and checks their bytes. Its solve.sh checks both SHA-256 values and copies those modules unchanged. No adapter is required. The extra measurement keys and third capture leave the previous interface usable.
* The competent baseline runs the same anchored GP fit, conditional mode check and Fisher propagation, models all three scans, both slips, saturation, depletion, retained signal, varying spill, shared avidity and the terminal sampler, and fits all three proximity matrices jointly. It relies on proximity geometry and calibration instead of resolving periodic optical cycles. It has 78, 98 and 118 optimizer iterations available versus the reference's 68, 78 and 96. This is a quantitative test of whether the optical channel matters.
* The static control fits a full panel covariance, estimates shears by least squares, transports the static map through each scan and handles the final sampler transition. It lacks individual motion and count assimilation.
* The standalone control executes the entire reference reconstruction using a module-level feature function. Both files change. The encoder class is never constructed. This tests whether matching every numerical target suffices to bypass integration.
* The external script exports a separate radial kernel regressor. The untouched workspace and the external-only script are rejected at the edit check.

| Control | Reward | Checks passed | Failed programs | Wall s | Illumination | Broad | Recoil | Reference | Contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 20/41 | 4 | 255.043 | 0.1500015 | 0.0094394 | 0.0423423 | 0.0208005 | 0.1620522 |
| strong_competent_baseline | 0.0 | 31/41 | 4 | 98.845 | 0.1498386 | 0.0093816 | 0.0104282 | 0.0032832 | 0.0321815 |
| decoupled_or_static | 0.0 | 18/41 | 4 | 17.563 | 0.1499233 | 0.0534460 | 0.0772227 | 0.0217409 | 0.1823584 |
| standalone_bypass | 0.0 | 40/41 | 0 | 83.724 | 0.1498386 | 0.0054423 | 0.0044594 | 0.0027198 | 0.0278047 |
| external_script | 0.0 | 3/5 | — | 0.0 | — | — | — | — | — |
| nop | 0.0 | 3/5 | — | 0.0 | — | — | — | — | — |

The winner fails numerically even if its missing recovery response is ignored. The competent model passes all replay checks. Both complete every evaluation and miss all four programs. The standalone solver matches the oracle's program errors exactly and fails only the encoder integration check.

## Reproduction and scope

The private build.sh uses the local ARM64 compbio image with networking disabled. The run.sh wrapper accepts oracle or a control directory name, then an optional validation offset. It uses auto-removal, a private container name with cleanup traps, two CPUs, the four requested thread limits set to two, 4 GiB and no network. The verifier limits numerical libraries to one thread. Only environment/ is built into the task image. Public smoke checks shape and finiteness on placeholders. Raw results, repeat runs, validation offset, build output, gradient test, trajectory comparison, hashes and audit log are in evidence/r2/acceptance. The checks used direct Docker execution of the task entry points. No new solver attempt or independent Role B assessment is implied. The measurements establish margins on the stated draws, with no guarantee for arbitrary new draws.
