# Role A engineering report

## Scope and execution

The seed's GPU flag was a starting recommendation. The inference subsystem runs within budget on CPU using the authorized ARM64 imaging image, so this task requests zero GPUs and no Compose override. It tests the paper's sequential inference problem with deterministic encoder outputs. The benchmark makes no patient-performance claim. The clinical training data, learned CNN, multi-layer deformable stack and optimizer are outside this inference exercise. See PROVENANCE.md for version differences and the line-level extraction record.

The task requires the solver to implement the measurement head in decoder.py and the identity and final measurement heads in evaluation_hook.py. The frozen path gathers fresh encoder proposals, prepends the live track embeddings and reference logits, performs the asymmetric attention update and predicts aligned reference boxes. The image is sampled on the aligned grid. Query projection scores compare the old and new content. The accepted embeddings and refined reference boxes are the input to the next decoder call. Track rows can only retain their own identity. Detection rows can refresh one existing ID or start a new one. Closed identities cannot be reconnected. The last calibration pass can correct each corner by at most two pixels and must retain the assigned axial support.

The source extracts use fixed analytic projections with the real torch attention operator. The score depends on the resulting coordinates and association decisions. The protected source check covers both prefixes and the complete box utility. A private perturbation test moved the track input to x=25 against a fresh x=27. The propagated output moved to x=25.99229 while the fresh row stayed at 27. The same probe checked empty detection, identity error zero, exclusion at exactly 0.1 IoU and rejection of duplicate tissue. An edited box utility was rejected before inference. See logs/probe. The development grader creates HU and proposal arrays separately from annotation arrays, invokes the workspace in a separate interpreter and reads only fixed-shape numeric output with pickle disabled. The benchmark assumes a trusted verifier. It provides no adversarial process isolation.

## Measurement problem

Each crowded development suite has 96 independent 18 × 120 × 144 CT volumes, 1,440 target identities, vessel distractors and false proposals. The generator varies native pitch and thickness, in-plane edge spread, ellipse orientation and axial phase, shared displacement, streaks, local texture, contrast, correlated noise, duplicate rate, localization error and missing interior detections. Every case includes crowded sites. A field audit found subpixel and one-pixel overhangs in two additional seed sets. The final generator translates each affected continuous trajectory and its proposals together before rendering so its tight boxes fit the field. The stress seeds are unchanged. The field check in a-controls/fields.py examines every target and counts fresh proposals on each plane. See logs/fields for the minimum edge clearance in pixels and maximum proposal count on each of the three suites. The hard subgroups include both near-overlapping lateral projections and adjacent node ends with no intervening blank plane.

| Regime | Main pressure |
|---|---|
| 00 | Mixed isolated and paired nodes |
| 01 | Thin sections, long tracks and misses |
| 02 | Thick sections and rapid changes |
| 03 | Low contrast at high noise |
| 04 | Oblique tracks and localization error |
| 05 | Broad edge spread |
| 06 | Duplicate-rich axial crowding |
| 07 | Interior proposal loss |
| 08 | Structured streaks |
| 09 | Consecutive end sections |
| 10 | Sheared sections with noise and blur |
| 11 | Thick sections with displacement and poor contrast |

The reference estimates elliptical geometry and local HU plane and contrast parameters jointly with robust weighted nonlinear updates. It uses a shape-based test for whether the current sequence has reached its distal cap. This prevents a new object from inheriting a mature ID simply because both end sections have similar widths. Pair costs combine estimated common displacement, size and adjacent query evidence. Global calibration estimates one translation per plane after eliminating each track's oblique line. The size estimator fits a latent axial phase and two transverse scales. A simpler shrinkage test was rejected during development because it prematurely truncated long objects.

## Controls

Each private control installs into a fresh instance. The untouched starter emits no objects. The standalone component detector uses 3D smoothing and connected components. It emitted 121 section rows when independently exercised on a volume (logs/standalone_smoke). The grading path ignores that new entry point and retains the starter output. The static tracker uses detection-only suppression and Hungarian overlap assignment with box validation. The strong baseline samples 32 radial profiles at subpixel resolution, repeatedly recenters an IRLS conic fit, suppresses duplicates, estimates shared displacement and damped velocities, solves a one-to-one assignment with appearance and scale costs, rejects tubes and smooths squared diameters. It completes the full suite with valid tracks.

## Repair and frozen replay

The original development suite remains under unread.7lfWE1/tests. Role B independently built the current task verifier with five targets per scan, 480 per suite. Both suites exercise the same interface and public limits. The frozen verifier passes only scan inputs to the inference subprocess, reads JSON predictions and keeps annotations in the parent. All four frozen test hashes and nine public hashes are unchanged.

The zero-shift initialization treated genuine synchronous displacement as evidence against the very tracks needed to measure it. The first projected least-squares solve now uses every eligible track at unit weight. Two subsequent solves reweight residuals against estimated motion. A weaker ridge limits shrinkage of genuine steps where few tracks overlap. The final center adds shared motion back to a confidence-weighted oblique fit. A 0.15% width reduction balances missed and excess area. The line fit uses both section confidence and a robust residual weight, and final corner clipping uses the full two-pixel bound. The axial profile receives more weight in the width estimate and the late robust HU scale is less aggressive on noisy edges. Association, coordinate limits and the data generator remain fixed.

Before repair the frozen suite passed 88/96. Respiratory center error was 0.207595268962 mm (-8.12% reserve).

After repair the frozen suite passed 96/96. Respiratory center error was 0.033222388801 mm (82.70% reserve).

| make(7,k) | Before sum, mm | After sum, mm | Common before | Common after |
| --- | --- | --- | --- | --- |
| 0 | 11.511556365 | 1.507549090 | 37 | 37 |
| 1 | 4.027092480 | 0.994649924 | 29 | 29 |
| 2 | 2.137206959 | 1.205434209 | 37 | 37 |
| 3 | 1.965870659 | 1.260071010 | 34 | 34 |
| 4 | 15.413270414 | 1.030689865 | 39 | 39 |
| 5 | 14.306345738 | 0.882361771 | 34 | 34 |
| 6 | 6.758212895 | 1.388023067 | 34 | 34 |
| 7 | 1.384333992 | 0.933822761 | 33 | 33 |

## Accuracy

Percentages give 100 × (1 − loss / ceiling) using each conditional area ceiling with the observed opposing loss. Worst rows take the smallest reserve per column across 12 regimes. Miss and false positive rates use the number of truth identities as denominator. All structural checks passed with zero violations. The independent frozen suite has substantial spare capacity. The first two additional seeds (fresh and holdout) informed calibration after their initial runs. The separate validation suite also exposed a narrow margin, leading to stronger rejection of overlapping enhancement in the local fit. The final independent sample was run after initial calibration. It motivated confidence weighting of the oblique fit to reduce center errors at lateral contacts. Its first run exposed an invalid output volume. The finalizer now intersects its corrected corners with the documented field bounds, maintaining the correction limit because the incoming boxes are already in bounds. All stress seeds are retained and reported. The large reserves on isolated metrics are reported without clipping. The crowded suites are the binding calibration workloads. No thresholds were changed to compensate for the different scene densities.

| Frozen | Missed area | Excess area | Center mm | Diameter mm | Change mm | Miss | FP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| routine | 0.0091588 (90.84%) | 0.0059762 (93.87%) | 0.0189363 (83.09%) | 0.0414999 (85.07%) | 0.0328883 (68.97%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| thin | 0.0079870 (92.07%) | 0.0050310 (94.89%) | 0.0125026 (88.84%) | 0.0382077 (86.26%) | 0.0282089 (73.39%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| thick | 0.0090922 (90.95%) | 0.0054306 (94.43%) | 0.0221995 (80.18%) | 0.0388881 (86.01%) | 0.0315013 (70.28%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| truncated_field_support | 0.0084578 (91.48%) | 0.0069319 (92.93%) | 0.0182723 (83.69%) | 0.0421993 (84.82%) | 0.0336495 (68.26%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| duplicate_peaks | 0.0089674 (90.99%) | 0.0066552 (93.18%) | 0.0187215 (83.28%) | 0.0408918 (85.29%) | 0.0313588 (70.42%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| broad_psf | 0.0105890 (89.10%) | 0.0095767 (90.06%) | 0.0272896 (85.79%) | 0.0480855 (82.70%) | 0.0369118 (79.15%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| low_enhancement | 0.0143770 (85.19%) | 0.0096423 (89.67%) | 0.0369440 (80.76%) | 0.0557880 (79.93%) | 0.0438888 (75.20%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| respiratory_step | 0.0208369 (78.44%) | 0.0102096 (88.42%) | 0.0332224 (82.70%) | 0.0547437 (80.31%) | 0.0459065 (74.06%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| vessel_bed | 0.0120902 (87.61%) | 0.0090633 (90.47%) | 0.0307311 (83.99%) | 0.0488363 (82.43%) | 0.0373350 (78.91%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| lateral_contact | 0.0109552 (88.84%) | 0.0083439 (91.31%) | 0.0225009 (88.28%) | 0.0550891 (80.18%) | 0.0355072 (79.94%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| axial_neighbors | 0.0109053 (89.11%) | 0.0058049 (93.96%) | 0.0216310 (88.73%) | 0.0454735 (83.64%) | 0.0345921 (80.46%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| streak_dropout | 0.0181997 (80.88%) | 0.0120008 (86.70%) | 0.0509494 (73.46%) | 0.0645400 (76.78%) | 0.0515160 (70.89%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| pooled | 0.0118634 (72.54%) | 0.0079562 (79.33%) | 0.0260871 (79.78%) | 0.0481037 (73.71%) | 0.0370262 (66.94%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |

| Crowded | Missed area | Excess area | Center mm | Diameter mm | Change mm | Miss | FP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 0.0347883 (19.47%) | 0.0304206 (20.99%) | 0.1021015 (20.85%) | 0.1449631 (20.79%) | 0.0873529 (22.01%) | 0.0034722 (93.06%) | 0.0000000 (100.00%) |
| dev worst | 21.36% | 35.27% | 18.46% | 23.37% | 24.34% | 66.67% | 100.00% |
| fresh | 0.0352157 (18.48%) | 0.0313943 (18.46%) | 0.1047146 (18.83%) | 0.1481661 (19.03%) | 0.0887817 (20.73%) | 0.0034722 (93.06%) | 0.0000000 (100.00%) |
| fresh worst | 24.18% | 27.31% | 21.72% | 19.92% | 23.82% | 66.67% | 100.00% |
| holdout | 0.0314672 (27.16%) | 0.0309377 (19.64%) | 0.1003644 (22.20%) | 0.1456393 (20.42%) | 0.0880401 (21.39%) | 0.0013889 (97.22%) | 0.0000000 (100.00%) |
| holdout worst | 28.27% | 28.56% | 16.80% | 23.21% | 15.71% | 83.33% | 100.00% |
| validation | 0.0333474 (22.81%) | 0.0306337 (20.43%) | 0.0992663 (23.05%) | 0.1407520 (23.09%) | 0.0852227 (23.91%) | 0.0041667 (91.67%) | 0.0000000 (100.00%) |
| validation worst | 39.33% | 31.73% | 16.92% | 24.55% | 21.50% | 50.00% | 100.00% |
| finalcheck | 0.0328708 (23.91%) | 0.0313613 (18.54%) | 0.1004580 (22.13%) | 0.1435595 (21.55%) | 0.0869521 (22.36%) | 0.0034722 (93.06%) | 0.0006944 (98.61%) |
| finalcheck worst | 31.05% | 25.04% | 15.08% | 20.07% | 19.52% | 83.33% | 83.33% |

| Suite | Seed | Seconds | Peak MiB | 600 s ratio | Repeat check |
| --- | --- | --- | --- | --- | --- |
| frozen | 735192 | 32.373, 29.39 | 478.64 | 18.53× | identical case observations and family scores |
| dev | 831509 | 42.946, 35.344 | 493.72 | 13.97× | 8ee7b817ec988f83efd430526428d674c54ffaaa0fc275288a41a8dcf34290d4 |
| fresh | 826405317 | 47.054, 32.961 | 493.04 | 12.75× | d0d05df85c1f4470da1e487d943293e8e0ff3f59ff68fd2964bc83f41a0356a3 |
| holdout | 193064821 | 43.277, 28.212 | 491.88 | 13.86× | 659d89010ff3a3f1752be6fefb68d92e55c3cd24bf632e5c76385ff4be160b49 |
| validation | 74051221 | 39.536, 30.423 | 493.13 | 15.18× | ee8d7bb17aba400db7ddbf40c3dcb1ae822df5dd20e967e324cb7d8291d98fe6 |
| finalcheck | 295083641 | 40.352, 29.719 | 493.17 | 14.87× | 765d8e7056b531385ae7b71386fe8557300fac8bb10d8693c3ccd699e4abf076 |

| Control | Frozen reward | Frozen failed regimes | Development reward | Development failed regimes |
| --- | --- | --- | --- | --- |
| nop | 0 | 12 | 0 | r00, r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11 |
| standalone_bypass | 0 | 12 | 0 | r00, r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11 |
| decoupled_or_static | 0 | 12 | 0 | r00, r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11 |
| strong_competent_baseline | 0 | axial_neighbors | 0 | r00, r02, r03, r04, r06, r07, r08, r10, r11 |
| taper | 0 | thin, broad_psf, respiratory_step, lateral_contact, streak_dropout | — | — |

The radial-profile control fails all five pooled continuous axes on the crowded suite. Seven regimes fail at least two continuous axes. Counting single-axis failures gives nine. On the frozen suite it merges consecutive targets, failing both conditional area limits and the miss cap in axial_neighbors, plus pooled missed area. The additional taper control reproduces Role B’s robust ellipse fit and Hungarian assignment with width-based early termination. It fails pooled missed area and five frozen regimes. The simpler independent baseline without early termination also scored zero in B-REPORT.md.

## Reproduction

Run ./dev build from the authoring directory. Use ./repair/run frozen oracle 11 and repeat with 12. Substitute dev, fresh, holdout, validation or finalcheck for the other suites. Replace oracle with a control directory name and omit the run index to reproduce controls. Run ./repair/native for a new Harbor job. The regression in a-controls/motion_regression.py checks a separate noiseless reverse step with staggered tracks. The single public smoke remains interface-only. Run python3 audit.py to refresh the public manifest and remove the temporary development image after verification.

Native Harbor oracle returned 1.0 with 96/96, no exception and identical case observations. Verification took 26.994 seconds. Inference took 21.587 seconds at peak RSS 592720 KiB. Evidence in repair/repair-1798581467/bme-134-ieeetmi-from-slice-to-se__JdYHW5v/verifier/results.json.

## Final checks

The minimum observed continuous reserve across the six workloads was 15.08% on finalcheck regime 04 center distance. The held-out samples are independent of the development seed. Their initial failures were used during repair, so the repeat checks measure determinism and regression coverage. They do not establish a statistical lower bound for other samples. The finalcheck pooled margins span 18.54%–23.91%. The only crowded pooled reserve above 24% is missed area on holdout (27.16%). No grade limits were relaxed. The stricter development workload remains private to respect the frozen replay.

The reverse-step regression had less than 0.028 mm maximum center displacement. Both field-edge checks and the interface smoke passed. See repair/regression.log and repair/solution.sha256. The protected files and test hashes were verified independently of the solution digests.

