# Role A repair verification for Round 2

The original independent verifier now awards **1.0 on 45/45 checks**. Before the repair, four motion limits failed. The updated verifier differs only in 27 stricter RMS ceilings, also published in the contract. Three reconstruction limits are unchanged. The source of the original verifier and the prior handoff are preserved under `repair/`.

## Signal path and defect

A complete replacement can have ordinary 54–97 Hz power. A single step also leaks energy into pilot bins. The estimator now requires more than one sample transition, plausible off-band power and positive matched amplitude on the electrode’s own pilot code. Adjacent contacts have orthogonal codes. At the lowest gain and strongest bridge the noiseless own-code fraction is exp(−1) × 0.64 ≈ 0.235. The detector allows a noisy response down to 0.12. The resulting mask gates both bridge inference and spatial fitting. The strong control received the identical detector.

The private regression covers all 199 interior step positions, 16 contacts and eight signed levels from 25 to 110 µV in magnitude. Power alone admitted 12,736 of 25,472 stepped rows. The repaired mask admitted zero, also rejecting all 3,184 flat rows and 3,184 high-amplitude broadband replacements. At 2 µV noise it retained 16,384/16,384 nominal contacts and 15,981/16,384 contacts with minimum gain and six maximal bridges. This is statistical detection. It accepted 460/16,384 pure noise rows of nominal amplifier variance without telemetry. See `results/repair/trace.log`.

After contact screening the adapter fits both bands against moving bridges, gains, individual cortical and interference fields and common pickup. It profiles posture, uses calibration subjects to separate cohort response from private tilt, and conditions the response and resting profile together. The repair uses heavier tails for the paired-band likelihood, adjusts activity-dependent covariance and applies smooth shrinkage near rest to avoid false quiet excursions. Compensation for strong suppressions and filter lag helps preserve focal changes. Only the input arrays enter this computation. See `architecture.md` and `PROVENANCE.md`.

The 11,656-byte prefix and independent CPU decoder are unchanged. Hooks on a separate 48-query motion run recorded four Gaussian layer calls in static, dynamic, static, dynamic order and 16 transitions per dynamic layer. With identical submitted arrays, disabling the counterpart gates raised reconstruction RMS from 0.050164 to 0.327375. The physical hard bounds, deployment path and scoring are enforced separately from the editable code. This synthetic research instrument has no clinical endpoint.

## Docker verification

The ARM64 image used the specified CPU base, default root, no network, two CPUs, all four thread caps at two, and a 3 GiB memory and swap cap. Each invocation used a new container and the installer or untouched starter followed by smoke and the real test entrypoint. The original run used the exact six verifier files listed in the independent report. The final generator, worker, decoder, prefix and shell entrypoint match those files. Only the ceiling dictionary changed in the Python grader.

| Run | Reward | Passed | Prepare s | Replay s | Full wall s | Combined MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen | 1.0 | 45/45 | 9.95 | 1.21 | 73.83 | 1405.1 | 1064.9 |
| dev1 | 1.0 | 45/45 | 9.30 | 1.04 | 75.53 | 1404.7 | 1065.9 |
| dev2 | 1.0 | 45/45 | 9.95 | 0.75 | 67.52 | 1403.6 | 1064.6 |
| fresh1 | 1.0 | 45/45 | 11.05 | 0.68 | 78.61 | 1426.0 | 1064.2 |
| fresh2 | 1.0 | 45/45 | 9.00 | 0.70 | 68.30 | 1405.1 | 1065.2 |
| stress1 | 1.0 | 45/45 | 10.02 | 0.73 | 85.35 | 1425.7 | 1064.8 |
| stress2 | 1.0 | 45/45 | 8.79 | 0.70 | 64.74 | 1425.6 | 1064.2 |
| final-nop | 0.0 | 20/45 | 0.68 | 0.05 | 57.93 | 920.5 | 764.7 |
| final-bypass | 0.0 | 1/45 | 0.00 | 0.00 | 0.09 | 34.9 | 302.9 |
| final-static | 0.0 | 15/45 | 5.79 | 0.48 | 62.81 | 1349.9 | 1018.2 |
| strong_competent_baseline | 0.0 | 17/45 | 8.71 | 0.63 | 72.90 | 1404.9 | 1064.2 |

All six final oracle runs passed the 6 integrity, 3 replay and 6 budget checks. Outputs were finite and in range, including all decoded physical bounds. The workspace stayed unchanged and the workers wrote no stdout. Each replay had zero maximum difference across the three arrays. Each pair reproduced all 30 full-precision scores and the 12 cohort metric records exactly. The longest verification took 85.35 s, giving 7.03× timeout headroom. The longest request took 1.26 s.

## Wrong controls

The untouched starter predicts zeros. The standalone adapter replaces the local decoder with direct inversion and fails the prefix check before scoring. The static baseline uses nominal maps and reciprocal gains. The strong baseline fits the pilot, bridge graph, gains, reference and bursts, estimates drifting projections by local multivariate ridge, filters paired contrast by temporal medians and conditions the calibrated posterior. It passes the 15 non-RMS checks. The table counts failed axes out of six per scope.

| Control | Reward | Pooled | Wet | Motion | Overlap | Rapid |
|---|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 5 | 5 | 5 | 5 | 5 |
| standalone_bypass | 0.0 | skipped | skipped | skipped | skipped | skipped |
| decoupled_or_static | 0.0 | 6 | 6 | 6 | 6 | 6 |
| strong_competent_baseline | 0.0 | 6 | 5 | 5 | 6 | 6 |

## Calibration and unseen seeds

Dev uses the 12 original independent cohorts, each with 96 calibration and 512 disjoint query subjects. Dev was used to improve the estimator and set limits. The pilot-only diagnostic had only 9.0% pooled quiet and 13.0% pooled reconstruction headroom. The final estimator at the original limits left up to 39.75% headroom. For each axis and scope the published ceiling is the smaller of the old ceiling and the dev error divided by 0.79, rounded to four decimals. There was no relaxation.

Fresh and Stress are separate 12-cohort suites. Each changes only the seed column in a container-local generator copy. Fresh was drawn after the final manifest was recorded. Stress was added to quantify variability after the first holdout. No settings were changed between them and neither was discarded. The original development seeds, both private seed lists, raw results and repeat receipts remain available. The independent grader pools selected scalar squared errors before the square root and takes the maximum of three cohort RMS values per regime. Headroom is 100 × (1 − RMS / ceiling). The binding margin for an axis is its smallest headroom across the five required comparisons.

| Axis | Dev binding | Fresh binding | Stress binding |
|---|---:|---:|---:|
| suppression | 20.98% | 19.37% | 18.85% |
| subject | 20.87% | 16.22% | 15.51% |
| change | 20.93% | 19.74% | 20.07% |
| lateralization | 20.96% | 17.66% | 20.04% |
| reconstruction | 20.37% | 20.67% | 20.10% |
| quiet | 20.91% | 22.83% | 17.92% |

Across both independent draws all six binding margins stay within 15%–24%. Four binding axes on each draw also reach the narrower 18%–24% target. Each of the 12 pooled comparisons is in that narrower band. The lower margins on Fresh are rapid subject (16.22%) and overlap lateralization (17.66%). On Stress they are rapid subject (15.51%) and rapid quiet (17.92%). These are point estimates on the recorded draws. The margin on a new generator is not guaranteed.

The loosest individual comparison is Fresh rapid suppression at 27.24%. Other nonbinding checks above 24% are Fresh wet quiet, rapid lateralization and rapid reconstruction, plus Stress motion suppression and motion subject. All remain below 28%. No recalibration used the holdout results.

All 30 checks are shown below, including nonbinding comparisons. Values are rounded for display only. The original motion results use the original limits and are reported separately in the independent report.

| Scope and axis | Limit | Dev RMS | Margin | Fresh RMS | Margin | Stress RMS | Margin | Strong RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled suppression | 0.1277 | 0.100910 | 20.98% | 0.099534 | 22.06% | 0.099109 | 22.39% | 0.181748 |
| Pooled subject | 0.0265 | 0.020964 | 20.89% | 0.021042 | 20.60% | 0.020993 | 20.78% | 0.027075 |
| Pooled change | 0.0601 | 0.047510 | 20.95% | 0.047446 | 21.05% | 0.047554 | 20.87% | 0.068826 |
| Pooled lateralization | 0.0877 | 0.069307 | 20.97% | 0.068610 | 21.77% | 0.068654 | 21.72% | 0.109868 |
| Pooled reconstruction | 0.0598 | 0.047455 | 20.64% | 0.047440 | 20.67% | 0.047416 | 20.71% | 0.073611 |
| Pooled quiet | 0.0418 | 0.033042 | 20.95% | 0.032255 | 22.83% | 0.032788 | 21.56% | 0.060784 |
| Wet suppression | 0.1192 | 0.094191 | 20.98% | 0.094628 | 20.61% | 0.094089 | 21.07% | 0.160001 |
| Wet subject | 0.0279 | 0.022034 | 21.03% | 0.022198 | 20.44% | 0.022559 | 19.14% | 0.026940 |
| Wet change | 0.0564 | 0.044594 | 20.93% | 0.044099 | 21.81% | 0.044614 | 20.90% | 0.061974 |
| Wet lateralization | 0.0824 | 0.065067 | 21.04% | 0.066528 | 19.26% | 0.064811 | 21.35% | 0.099363 |
| Wet reconstruction | 0.0621 | 0.049065 | 20.99% | 0.047563 | 23.41% | 0.048287 | 22.24% | 0.072453 |
| Wet quiet | 0.0430 | 0.033987 | 20.96% | 0.032626 | 24.13% | 0.032712 | 23.93% | 0.060809 |
| Motion suppression | 0.1392 | 0.109995 | 20.98% | 0.107833 | 22.53% | 0.105010 | 24.56% | 0.168961 |
| Motion subject | 0.0300 | 0.023738 | 20.87% | 0.023093 | 23.02% | 0.022552 | 24.83% | 0.028459 |
| Motion change | 0.0611 | 0.048239 | 21.05% | 0.047972 | 21.49% | 0.048834 | 20.07% | 0.064913 |
| Motion lateralization | 0.0976 | 0.077128 | 20.98% | 0.074501 | 23.67% | 0.075690 | 22.45% | 0.109557 |
| Motion reconstruction | 0.0687 | 0.054240 | 21.05% | 0.053055 | 22.77% | 0.053055 | 22.77% | 0.077541 |
| Motion quiet | 0.0461 | 0.036447 | 20.94% | 0.035337 | 23.35% | 0.036209 | 21.45% | 0.063818 |
| Overlap suppression | 0.1184 | 0.093511 | 21.02% | 0.095469 | 19.37% | 0.096078 | 18.85% | 0.187258 |
| Overlap subject | 0.0269 | 0.021230 | 21.08% | 0.021579 | 19.78% | 0.021361 | 20.59% | 0.028817 |
| Overlap change | 0.0550 | 0.043464 | 20.97% | 0.044141 | 19.74% | 0.043613 | 20.70% | 0.065044 |
| Overlap lateralization | 0.0815 | 0.064420 | 20.96% | 0.067106 | 17.66% | 0.065169 | 20.04% | 0.113240 |
| Overlap reconstruction | 0.0607 | 0.048040 | 20.86% | 0.047817 | 21.22% | 0.048497 | 20.10% | 0.078573 |
| Overlap quiet | 0.0402 | 0.031793 | 20.91% | 0.030604 | 23.87% | 0.032244 | 19.79% | 0.064033 |
| Rapid suppression | 0.1541 | 0.121729 | 21.01% | 0.112121 | 27.24% | 0.117502 | 23.75% | 0.231639 |
| Rapid subject | 0.0247 | 0.019498 | 21.06% | 0.020694 | 16.22% | 0.020870 | 15.51% | 0.025922 |
| Rapid change | 0.0718 | 0.056701 | 21.03% | 0.055923 | 22.11% | 0.057267 | 20.24% | 0.084222 |
| Rapid lateralization | 0.0971 | 0.076670 | 21.04% | 0.073453 | 24.35% | 0.075953 | 21.78% | 0.123972 |
| Rapid reconstruction | 0.0574 | 0.045709 | 20.37% | 0.043302 | 24.56% | 0.045454 | 20.81% | 0.071821 |
| Rapid quiet | 0.0437 | 0.034494 | 21.07% | 0.033345 | 23.70% | 0.035867 | 17.92% | 0.060214 |

## Reproduction and hygiene

Run `repair/recheck` from this directory for a new Docker replay. Run `python3 -B repair/verify.py` to audit the existing results. The relevant run directories under `results/repair/` are named in the timing table. The manifest files are `final.sha256` and `controls.sha256`. Development experiments and previous rounds are excluded from the final counts. A live edit to the private launcher caused a redundant host copy to fail after Docker had already saved three receipts. The initial receipts are in `first-receipts/`. The table uses clean replays of those three runs with identical scores.

The contract fixes 200 Hz sample times, window order, boundary conventions, pilot phase, reference amplitudes, units, sign and feature order, recurrence reset, calibration separation, inclusive intervals, strict selection predicates, scalar pooling, worst-cohort reduction, numerical promotion and every threshold. There is no tie-dependent selection. The single tiny smoke checks interface and finiteness. Source extraction, license, Harbor schema, anonymous identifiers and hashes were verified with `audit.py`. Only the contract changed among public files.
