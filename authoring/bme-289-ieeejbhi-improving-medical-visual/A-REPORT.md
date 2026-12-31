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

## Oracle evidence

The fresh root is 979106457. Each row below reports the verifier's own result. The replay differences for covariance, M, F and p are exactly zero. The two trials per root agree exactly on every site value and derived score.

| Run | Reward | Checks passed | Inner s | Wall s | Peak sum MiB | Max slot load |
| --- | --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 51/51 | 94.162 | 97.605 | 1847.31 | 0.999990 |
| dev2 | 1.0 | 51/51 | 124.682 | 126.975 | 1840.19 | 0.999990 |
| fresh1 | 1.0 | 51/51 | 121.864 | 125.427 | 1820.26 | 0.999990 |
| fresh2 | 1.0 | 51/51 | 108.193 | 110.739 | 1837.04 | 0.999990 |

The slowest inner evaluation leaves 7.02× and the slowest test.sh wall time leaves 7.09×. Against the previous 600 s outer budget the same wall time leaves 4.73×. Peak sum is the sum of the two process high-water marks. The highest was 1847.31 MiB.

Headroom is 100 × (1 − error / ceiling). Each regime ceiling is evaluated on all six means. The binding regime value below is the largest mean separately for each metric and seed. The 12 binding margins range from 15.43% to 20.62% across the two roots. Easier individual regimes can have more room. Decisions use unrounded values.

| Scope | Error | Ceiling | Dev | Dev margin | Fresh | Fresh margin |
| --- | --- | --- | --- | --- | --- | --- |
| pooled | Covariance | 0.257 | 0.20831 | 18.95% | 0.20855 | 18.85% |
| pooled | Miss | 0.197 | 0.15784 | 19.88% | 0.16660 | 15.43% |
| pooled | False | 0.337 | 0.27165 | 19.39% | 0.27096 | 19.60% |
| pooled | Field | 0.480 | 0.38560 | 19.67% | 0.39285 | 18.16% |
| pooled | Spatial | 0.189 | 0.15143 | 19.88% | 0.15322 | 18.93% |
| pooled | Contrast | 0.389 | 0.31422 | 19.22% | 0.31530 | 18.95% |
| max_regime | Covariance | 0.265 | 0.21681 | 18.19% | 0.21349 | 19.44% |
| max_regime | Miss | 0.236 | 0.18734 | 20.62% | 0.19472 | 17.49% |
| max_regime | False | 0.441 | 0.35245 | 20.08% | 0.36889 | 16.35% |
| max_regime | Field | 0.563 | 0.45325 | 19.49% | 0.45760 | 18.72% |
| max_regime | Spatial | 0.215 | 0.17270 | 19.67% | 0.17310 | 19.49% |
| max_regime | Contrast | 0.444 | 0.35921 | 19.10% | 0.36002 | 18.91% |

## Negative controls

All five ran against the same 24-site development verifier. The first three completed all six regimes with valid readers, allocation, replay and resource checks. The two interface controls stopped at the missing forecast.

| Control | Reward | Passed | Regimes failed | Wall s | Pooled covariance, miss, false, field, spatial, contrast |
| --- | --- | --- | --- | --- | --- |
| r1_winner | 0.0 | 9/51 | 6/6 | 861.121 | 0.3870, 0.5263, 0.4797, 0.8771, 0.6807, 1.0022 |
| strong_competent_baseline | 0.0 | 28/51 | 6/6 | 110.822 | 0.2083, 0.2473, 0.3239, 0.5411, 0.2315, 0.4741 |
| decoupled_or_static | 0.0 | 16/51 | 6/6 | 47.708 | 0.2083, 0.2500, 0.7500, 1.1401, 0.7845, 1.2335 |
| standalone_bypass | 0.0 | 4/11 | No scores | 3.484 | No workspace forecast |
| nop | 0.0 | 4/11 | No scores | 6.041 | No workspace forecast |

The recovered winner completed the 875 s inner evaluation in 859.402 s and passed all nine non-metric checks. It failed every one of the 36 regime ceilings and six pooled limits. As the time margin was small under shared load, reruns may be sensitive to scheduling.

The strong baseline uses the full calibration, latent program search, nuisance projection, prior fit and probability model. Its Gaussian blur approximation matches integrated signal, centroid and covariance of the pulse pair. It transfers the fitted mass back to the predicted sharp width. The static control uses the calibrated report anchor and a constant 0.75 support. The standalone implementation installs the full solution in a separate directory and runs its smoke study there. The public extension points remain empty. Nop leaves the starter untouched.

| Regime | Failed winner ceilings | Failed strong baseline ceilings |
| --- | --- | --- |
| oblique_parallax_warp | Covariance, Miss, False, Field, Spatial, Contrast | Miss, Spatial, Contrast |
| subtractive_cancellation | Covariance, Miss, False, Field, Spatial, Contrast | Miss, Field, Spatial, Contrast |
| additive_ghost_retention | Covariance, Miss, False, Field, Spatial, Contrast | Spatial, Contrast |
| boundary_large_shift | Covariance, Miss, False, Field, Spatial, Contrast | Miss, Spatial, Contrast |
| clutter_anatomy_devices | Covariance, Miss, False, Field, Spatial, Contrast | Miss, Field, Spatial, Contrast |
| compound_shift_overlap | Covariance, Miss, False, Field, Spatial, Contrast | Miss, Spatial, Contrast |

## Handoff

Role A Docker verification is complete. The temporary tag was removed and no task containers remained. The controls establish failure on this suite. A new independent model attempt has yet to be run. See PUBLIC-HANDOFF.md for the anonymous surface, r2/README.md for reproduction, r2/checks.log for assertions, and the individual logs and JSON for scores by site and regime. The archived Round 1 B and C reports describe that round only.
