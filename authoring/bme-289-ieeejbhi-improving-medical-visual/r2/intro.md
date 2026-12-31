# Round 2 Role A verification

Task `bme-289-ieeejbhi-improving-medical-visual` retains one chest phantom study, theme `T03_MIC` and stack `imaging-gpu`. Evaluation runs offline on two CPU cores on linux/arm64. The benchmark models acquisition and attribution errors on synthetic inserts. Its operating limits have no patient-care interpretation.

## What changed

* The same nominal descriptor can now move with the eccentric insert mount. The orientation and elongation interact with the lung-specific mounting direction. This changes the image covariance for the report-only cohort and the anchor for both exposures.
* Each packet interleaves two anonymous acquisition programs. Opposed stage motions have independent gain, stroke and prior strength. Each study adds common trigger jitter and row-specific deviations. The observed current image averages two offset log projections. The target is sharp at the midpoint before gain. Strong prior retention and cancellation can each be confused with a moving insert. The same nuisance realization can affect assignment, support and measured mass.
* The six error measures retain both pooled and worst-regime limits. Each sentence uses the same evidence for support and mass. The real visual columns have finite capacity. Increasing support for weak evidence can recover a missed row and assign extra attenuation to resolved findings. Fitting the observed width as an intrinsic width can preserve total mass while degrading localization and conditional contrast.
* One report-only forecast precedes four irrevocable packet calls at each site. Only the current packet and calibration archive enter the paired call. The verifier reads candidate features through independent operators and replays the first site at the end. As before, the code is trusted to follow the offline and input-only rules. The process boundary is for isolation of readouts and staged delivery.
* The clutter and compound crowding regimes each have six independent sites. Each of the other four regimes has three. The six means have equal weight, with 6,144 report-only and 6,144 paired studies overall before replay. Two development roots exposed wide variation in false alarms from chance overlap with devices. Extra sampling reduced the difference in worst-regime False from 0.0485 to 0.0051. The verification budget increased from 600 to 900 seconds including setup, with 875 seconds inside the evaluator, to allow the slow archived strategy to complete on the shared host. CPU allocation, the 3072 MiB peak sum and the solver budget are unchanged.
* Both immutable modules, smoke fixture and Dockerfile are byte-identical to Round 1. The fixed mechanism is described in PROVENANCE.md. The upstream attention class and clone helper match the pinned syntax trees. The public and independent readers gave identical covariance, support, maps and fields on the private fixture. Permuting sentences permuted their evidence and repeating an allocation four times failed capacity. A separate audit independently rasterized the pulses and midpoint for 72 studies covering every regime and both prior signs. See r2/integrity.log, readers.log and physics.log. No credentials, weights, source identifiers or test distributions are bundled in the seven public files.

## Recovery and calibration

The winning Harbor trial was `bme-sol-bme-289-ieeejbhi-improvi-r1-a1-1798714838/bme-289-ieeejbhi-improving-medic__PMEyFek`. The archive had no workspace snapshot. The ten successful edit commands in agent/codex.txt agree with the session rollout. Replaying those edits against the archived public modules, excluding backup copies and local tests, reproduces all three files in a-controls/r1_winner byte for byte. See r2/recover.py, edits.sh, recovery.log and controls.sha256. The entrypoint copies those files unchanged. The strategy estimates one packet translation and fits a single current Gaussian against each candidate prior. The new programs and pulse paths violate both assumptions.

The private solution fits an orientation-sensitive site transfer from the calibration pairs. It profiles out the prior in matched-filter space, groups studies by their two-pulse response and estimates within-program displacement. It fits both pulses and the prior together in local windows with background removal, robust weights, competition from other rows and conditional amplitude shrinkage. It uses only the permitted arrays. It supplies projected features to the fixed upstream readers.

Development used roots 63819527 and 91363514 followed by four pilot holdouts on the 21-site design. The official development run uses the first root. The earlier 18-site pilots, a generator error caught before scoring and the four pre-release holdouts are excluded from release evidence. The pilot holdouts each passed 51 checks but fell below the requested margin on one or more axes.

| Development pilot | Worst margin | Metric |
| --- | --- | --- |
| 730311846 | 13.71% | Worst Spatial |
| 321328062 | 13.28% | Worst Miss |
| 872246950 | 14.50% | Worst False |
| 684779277 | 14.93% | Worst Miss |

The first three pilots informed the numerical ceilings. The fourth exposed residual variation in Miss at crowded sites. Three more independent compound sites were added per root. The oracle and the data model stayed fixed. The final two support ceilings were set with the expanded samples. See r2/limits.log and the calibration1 through calibration4 directories for pilot scores, earlier limits and interrupted pre-release runs. The holdout for the final design was drawn after hashing all twelve release files. Only the root seed changed inside the validation container. All runs used the specified temporary image, no network, automatic removal, a two-core cap and all four thread caps of two.
