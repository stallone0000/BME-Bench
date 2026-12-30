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

The zero-shift initialization treated genuine synchronous displacement as evidence against the very tracks needed to measure it. The first projected least-squares solve now uses every eligible track at unit weight. Two subsequent solves reweight residuals against estimated motion. A weaker ridge limits shrinkage of genuine steps where few tracks overlap. The final center blends 94% of the motion-corrected estimate with 6% of the measurement. A 0.15% width reduction balances missed and excess area. The line fit mildly discounts wide sections prone to contact, and final corner clipping uses the full two-pixel bound. The axial profile receives more weight in the width estimate and the late robust HU scale is less aggressive on noisy edges. Association, coordinate limits and the data generator remain fixed.

Before repair the frozen suite passed 88/96. Respiratory center error was 0.207595268962 mm (-8.12% reserve).

After repair the frozen suite passed 96/96. Respiratory center error was 0.031077371532 mm (83.81% reserve).

| make(7,k) | Before sum, mm | After sum, mm | Common before | Common after |
| --- | --- | --- | --- | --- |
| 0 | 11.511556365 | 1.276536037 | 37 | 37 |
| 1 | 4.027092480 | 0.956850321 | 29 | 29 |
| 2 | 2.137206959 | 1.156920765 | 37 | 37 |
| 3 | 1.965870659 | 1.157691438 | 34 | 34 |
| 4 | 15.413270414 | 1.008411792 | 39 | 39 |
| 5 | 14.306345738 | 0.887132865 | 34 | 34 |
| 6 | 6.758212895 | 1.282928336 | 34 | 34 |
| 7 | 1.384333992 | 0.881960360 | 33 | 33 |

## Accuracy

Percentages give 100 × (1 − loss / ceiling) using each conditional area ceiling with the observed opposing loss. Worst rows take the smallest reserve per column across 12 regimes. Miss and false positive rates use the number of truth identities as denominator. All structural checks passed with zero violations. The independent frozen suite has substantial spare capacity. The first two additional seeds (fresh and holdout) informed calibration after their initial runs. The separate validation suite also exposed a narrow margin, leading to stronger rejection of overlapping enhancement in the local fit. Finalcheck was reserved until the accuracy calibration was complete. Its first run exposed an invalid output volume. The finalizer now intersects its corrected corners with the documented field bounds, maintaining the correction limit because the incoming boxes are already in bounds. All stress seeds are retained and reported. The large reserves on isolated metrics are reported without clipping. The crowded suites are the binding calibration workloads. No thresholds were changed to compensate for the different scene densities.

| Frozen | Missed area | Excess area | Center mm | Diameter mm | Change mm | Miss | FP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| routine | 0.0092024 (90.80%) | 0.0060197 (93.82%) | 0.0191044 (82.94%) | 0.0414999 (85.07%) | 0.0328995 (68.96%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| thin | 0.0080249 (92.03%) | 0.0050689 (94.85%) | 0.0128155 (88.56%) | 0.0382077 (86.26%) | 0.0282532 (73.35%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| thick | 0.0091241 (90.91%) | 0.0054625 (94.40%) | 0.0224418 (79.96%) | 0.0388881 (86.01%) | 0.0314719 (70.31%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| truncated_field_support | 0.0085217 (91.41%) | 0.0069967 (92.86%) | 0.0186090 (83.38%) | 0.0421993 (84.82%) | 0.0336902 (68.22%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| duplicate_peaks | 0.0090252 (90.92%) | 0.0067135 (93.12%) | 0.0191259 (82.92%) | 0.0408918 (85.29%) | 0.0313320 (70.44%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| broad_psf | 0.0106190 (89.07%) | 0.0096066 (90.02%) | 0.0273054 (85.78%) | 0.0480855 (82.70%) | 0.0369187 (79.14%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| low_enhancement | 0.0144941 (85.06%) | 0.0097586 (89.53%) | 0.0376421 (80.39%) | 0.0557880 (79.93%) | 0.0440834 (75.09%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| respiratory_step | 0.0203663 (79.01%) | 0.0097355 (89.00%) | 0.0310774 (83.81%) | 0.0547437 (80.31%) | 0.0443874 (74.92%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| vessel_bed | 0.0121952 (87.49%) | 0.0091685 (90.35%) | 0.0311809 (83.76%) | 0.0488363 (82.43%) | 0.0375471 (78.79%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| lateral_contact | 0.0110363 (88.75%) | 0.0084254 (91.22%) | 0.0234754 (87.77%) | 0.0550891 (80.18%) | 0.0358062 (79.77%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| axial_neighbors | 0.0109665 (89.05%) | 0.0058664 (93.89%) | 0.0220073 (88.54%) | 0.0454735 (83.64%) | 0.0345834 (80.46%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| streak_dropout | 0.0181885 (80.90%) | 0.0119945 (86.71%) | 0.0510585 (73.41%) | 0.0645400 (76.78%) | 0.0514805 (70.91%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |
| pooled | 0.0118733 (72.52%) | 0.0079667 (79.31%) | 0.0262453 (79.65%) | 0.0481037 (73.71%) | 0.0369553 (67.00%) | 0.0000000 (100.00%) | 0.0000000 (100.00%) |

| Crowded | Missed area | Excess area | Center mm | Diameter mm | Change mm | Miss | FP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 0.0349326 (19.14%) | 0.0304796 (20.83%) | 0.1033865 (19.86%) | 0.1444795 (21.05%) | 0.0874442 (21.92%) | 0.0034722 (93.06%) | 0.0000000 (100.00%) |
| dev worst | 19.79% | 33.76% | 18.92% | 23.37% | 24.50% | 66.67% | 100.00% |
| fresh | 0.0352842 (18.32%) | 0.0314068 (18.42%) | 0.1060598 (17.78%) | 0.1478732 (19.19%) | 0.0886008 (20.89%) | 0.0034722 (93.06%) | 0.0000000 (100.00%) |
| fresh worst | 23.91% | 27.00% | 20.95% | 19.92% | 23.81% | 66.67% | 100.00% |
| holdout | 0.0314162 (27.28%) | 0.0308467 (19.88%) | 0.1001880 (22.33%) | 0.1454682 (20.51%) | 0.0880866 (21.35%) | 0.0013889 (97.22%) | 0.0000000 (100.00%) |
| holdout worst | 28.44% | 28.75% | 18.44% | 23.21% | 15.60% | 83.33% | 100.00% |
| validation | 0.0332689 (22.99%) | 0.0305510 (20.65%) | 0.0989176 (23.32%) | 0.1407093 (23.11%) | 0.0853208 (23.82%) | 0.0041667 (91.67%) | 0.0000000 (100.00%) |
| validation worst | 38.90% | 31.67% | 16.19% | 24.55% | 21.13% | 50.00% | 100.00% |
| finalcheck | 0.0329636 (23.70%) | 0.0314153 (18.40%) | 0.1011852 (21.56%) | 0.1434130 (21.63%) | 0.0869704 (22.35%) | 0.0034722 (93.06%) | 0.0006944 (98.61%) |
| finalcheck worst | 29.78% | 23.91% | 12.79% | 20.07% | 19.45% | 83.33% | 83.33% |

| Suite | Seed | Seconds | Peak MiB | 600 s ratio | Repeat check |
| --- | --- | --- | --- | --- | --- |
| frozen | 735192 | 38.187, 42.456 | 478.17 | 14.13× | identical case observations and family scores |
| dev | 831509 | 56.495, 54.382 | 493.1 | 10.62× | d576a42c2be6125b7b6950732ea5ce74a9483d2aeaa0a99d70ec3487a2ea96e7 |
| fresh | 826405317 | 54.458, 43.192 | 492.53 | 11.02× | cf7aefb0837fa1746d666be29a21daf75d0ee6fe4364dc7a35758a820e69dedf |
| holdout | 193064821 | 49.857, 43.885 | 492.5 | 12.03× | 4280ee7160149d94e9de1410d00253f66d77b16bc2991adacbc6a103e19d1f66 |
| validation | 74051221 | 56.83, 51.977 | 492.8 | 10.56× | d32c247e717ab70f9b9fee7e81b3a424bf79e6f89827548036abff220a42f90f |
| finalcheck | 295083641 | 50.337, 56.186 | 492.44 | 10.68× | 3992c4f567eeaa41059f6266f1407bc4e45e9a21704181a71e58042201e45752 |

| Control | Frozen reward | Frozen failed regimes | Development reward | Development failed regimes |
| --- | --- | --- | --- | --- |
| nop | 0 | 12 | 0 | r00, r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11 |
| standalone_bypass | 0 | 12 | 0 | r00, r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11 |
| decoupled_or_static | 0 | 12 | 0 | r00, r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11 |
| strong_competent_baseline | 0 | axial_neighbors | 0 | r00, r02, r03, r04, r06, r07, r08, r10, r11 |
| taper | 0 | thin, broad_psf, respiratory_step, lateral_contact, streak_dropout | — | — |

The radial-profile control fails all five pooled continuous axes on the crowded suite. Seven regimes fail at least two continuous axes. Counting single-axis failures gives nine. On the frozen suite it merges consecutive targets, failing both conditional area limits and the miss cap in axial_neighbors, plus pooled missed area. The additional taper control reproduces Role B’s robust ellipse fit and Hungarian assignment with width-based early termination. It fails pooled missed area and five frozen regimes. The simpler independent baseline without early termination also scored zero in B-REPORT.md.

## Reproduction

Run ./dev build from the authoring directory. Use ./repair/run frozen oracle 9 and repeat with 10. Substitute dev, fresh, holdout, validation or finalcheck for the other suites. Replace oracle with a control directory name and omit the run index to reproduce controls. Run ./repair/native for a new Harbor job. The regression in a-controls/motion_regression.py checks a separate noiseless reverse step with staggered tracks. The single public smoke remains interface-only. Run python3 audit.py to refresh the public manifest and remove the temporary development image after verification.

Native Harbor oracle returned 1.0 with 96/96, no exception and identical case observations. Verification took 38.809 seconds. Inference took 30.300 seconds at peak RSS 594624 KiB. Evidence in repair/repair-1798581306/bme-134-ieeetmi-from-slice-to-se__wEj2Eyr/verifier/results.json.
