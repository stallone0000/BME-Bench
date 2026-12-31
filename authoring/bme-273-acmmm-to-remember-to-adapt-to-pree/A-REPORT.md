# Role A repair and verification

## Evidence and scope

The older B-STATUS.json reports a failing solver and 14 gain violations. The later B-REPORT.md describes an already repaired reference. On inspection the installed solver already had a leverage correction, whitened setup comparison and the wider peak interval. The prior private A report still showed two margins above 24% on a camera-matched confirmation set. This pass checked the implementation, corrected a residual initialization problem and used independent draws without camera matching. The private B records are preserved for the reviewer.

The precise source and paper mapping is in PROVENANCE.md. The benchmark runs the CPU port of the upstream continual adaptation loop with optical-density signals from registered facial regions. Its teacher and student carry residual weights from one calibration to the next. Eight cyclic spatial crops feed the temporal and spectral uncertainty estimate, grouped Fisher protection, weighted pseudo-label, current and future gradient comparison, masked correction and moving teacher. The evaluator runs its fixed copy after each proposal and computes the Hann spectrum on the blind exposure. The private regression separately executes the installed trainer and counts student changes beyond decay. The original video network, supervised training and face detection are outside this calibration task. No patient data, model downloads or GPU are needed.

## Repair

For up to five shared optical factors, the sixth eigenvalue provides an initial noise reference. Projecting away a fixed five components had selected arbitrary directions inside a repeated noise eigenspace during dormancy. A controlled one-factor covariance showed an estimated channel variance of 0.02057 for known variance 0.25. The new initializer removes only resolved directions. Orthogonal residual power is divided by the projector diagonal with a small leverage floor. Five diagonal factor-analysis iterations re-estimate active rank and subtract common power above the whitened noise floor. This removes the squared-leverage error. A finite sample with unequal noise still yields an estimate.

Each camera stores running log noise variances, covariance, a five-dimensional whitened basis, out-of-band scatter and calibration spectra. Retrieval combines log-variance distance with residual energy in the stored coordinates. A returning camera can excite only a subset of the old directions. The code calculates each candidate distance once. The independent regression checks two orthogonal setups with identical detector noise followed by one- and two-factor returns. It also checks assignment on every physical pair using labels available only to that private diagnostic.

The generalized eigenbeam pilot discounts modes with weak sensitivity to the skin prior. A 10 s DCT-II has 3 bpm spacing. The peak helper searches bins 13 through 54 inclusive, bracketing both 40 and 160 bpm. The power estimate starts at the same low bin and counts the included bins directly. Harmonic exclusion, drift-weighted covariance, a second eigenbeam, power correction and compensation for carried student decay determine the submitted head. The private regression checks all 42 bins against out-of-band distractors and seven edge rates at eight phases.

## Limits and independence

The generator, development seeds, 12 regimes, schedules, hard gain guard, scoring formulae, worker and immutable trainer remain unchanged. The contract clarifies crop indexing, within-exposure stability, spectrum precision, replay tolerance and memory accounting. Day-1 files have been scanned and hashed in PUBLIC-HANDOFF.md. The CPU configuration passes the Harbor 0.28.0 schema. The numbers below come from Docker test.sh runs with two CPUs, networking disabled, thread limits and a 3 GiB cgroup. Each run installs the reference through solve.sh in a new container.

Two calibration draws were retained in repair/. The first (independent) preceded the adaptive initialization and gave 25.61% pooled gain margin. We tightened pooled gain and the two disturbance maxima. The second (release) with the current estimator gave 25.13% worst spectral margin. We then tightened the spectrum maximum. The comparison table uses the limits in effect at the start of this pass and the final ones. All four changes reduce slack. Neither calibration draw counts as the final independent result. All draws used the full physical generator and fresh probe streams. The independent verification changes only the two default seeds and uses no camera matching, case filtering or score-based selection. The measured percentages apply to these runs and can vary on other draws.

## Suite seeds

| Role | Directory | Suite | Isolation probe |
| --- | --- | --- | --- |
| Development | tests | 741900 | 918273 |
| Calibration 1 | independent | 123274376965964073 | 441645906194174049 |
| Calibration 2 | release | 1100497501939263545 | 891037575936195574 |
| Final unseen | prospective | 566510598013258133 | 887636764674118833 |

Margin is 100 × (1 − loss / ceiling). Worst uses the largest of the 12 regime means on each axis. Values are rounded only for display.

## Continuous losses

| Scope | Axis | Previous | Final | Regime | Dev | Margin | Regime | Unseen | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pooled | gain | 0.0116 | 0.0112 | All | 0.00930351 | 16.93% | All | 0.00897863 | 19.83% |
| Pooled | light | 0.077 | 0.077 | All | 0.06146376 | 20.18% | All | 0.06202004 | 19.45% |
| Pooled | motion | 0.0635 | 0.0635 | All | 0.05011404 | 21.08% | All | 0.05106975 | 19.58% |
| Pooled | noise | 0.295 | 0.295 | All | 0.23921831 | 18.91% | All | 0.23533514 | 20.23% |
| Pooled | spectrum | 0.0295 | 0.0295 | All | 0.02401787 | 18.58% | All | 0.02361849 | 19.94% |
| Worst | gain_adj | 0.069 | 0.069 | R07 | 0.05808860 | 15.81% | R07 | 0.05355550 | 22.38% |
| Worst | light | 0.097 | 0.095 | R12 | 0.07517288 | 20.87% | R06 | 0.07835505 | 17.52% |
| Worst | motion | 0.0805 | 0.0795 | R06 | 0.06239814 | 21.51% | R06 | 0.06090927 | 23.38% |
| Worst | noise | 0.45 | 0.45 | R07 | 0.36952279 | 17.88% | R07 | 0.36319593 | 19.29% |
| Worst | spectrum | 0.045 | 0.0442 | R07 | 0.03542765 | 19.85% | R07 | 0.03599986 | 18.55% |

## Docker verification

| Run | Reward | Passed | Guard failures / 2304 | Verifier s | Peak RSS MiB | Cgroup peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| final-dev1 | 1.0 | 22/22 | 0 | 27.694 | 1675.55 | 1246.7 |
| final-dev2 | 1.0 | 22/22 | 0 | 29.34 | 1675.36 | 1246.6 |
| prospective1 | 1.0 | 22/22 | 0 | 31.548 | 1675.19 | 1246.5 |
| prospective2 | 1.0 | 22/22 | 0 | 26.921 | 1675.69 | 1246.4 |

Both suites reproduced all pooled and per-regime metrics exactly in separate containers. Each run passed two source integrity checks, worker startup, stream replay, 12 regime checks, five pooled checks and the memory check. The 600 s timeout is 19.0 times the slowest verification. A hard guard permits zero violations. The memory cap is 3072 MiB.

## Installed trainer regression

| Suite | Correct assignments | Active corrections | Max norm ≤2 | Min gain ≥0.2 | Max gain ≤1.8 |
| --- | --- | --- | --- | --- | --- |
| dev | 2304 | 1760 | 0.766568 | 0.890153 | 1.0961 |
| prospective | 2304 | 1791 | 0.682739 | 0.901032 | 1.096538 |

## Regime means for final-dev1

| Regime | Gain | gain_adj | light | motion | noise | spectrum | Guard failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R01_nominal_persistent | 0.0054044 | 0.0300639 | 0.0532443 | 0.0414495 | 0.2135574 | 0.0194359 | 0 |
| R02_dormant_light_return | 0.0058500 | 0.0316305 | 0.0491449 | 0.0469924 | 0.2232654 | 0.0211221 | 0 |
| R03_dormant_motion_return | 0.0083270 | 0.0345879 | 0.0552827 | 0.0421967 | 0.2274265 | 0.0210664 | 0 |
| R04_abrupt_aba_revisit | 0.0085782 | 0.0348901 | 0.0600149 | 0.0509518 | 0.2278672 | 0.0214197 | 0 |
| R05_multi_abc_revisit | 0.0090160 | 0.0345113 | 0.0622874 | 0.0504396 | 0.2207960 | 0.0209366 | 0 |
| R06_inband_harmonic_jamming | 0.0100820 | 0.0361154 | 0.0705517 | 0.0623981 | 0.2254555 | 0.0275551 | 0 |
| R07_high_heteroscedastic_noise | 0.0154198 | 0.0580886 | 0.0631139 | 0.0501236 | 0.3695228 | 0.0354276 | 0 |
| R08_strong_bursty_motion | 0.0078000 | 0.0332850 | 0.0539513 | 0.0424151 | 0.2207068 | 0.0201356 | 0 |
| R09_chromatic_camera_shift | 0.0088433 | 0.0354463 | 0.0584152 | 0.0486195 | 0.2303890 | 0.0220415 | 0 |
| R10_drifting_transfer_patterns | 0.0077134 | 0.0332740 | 0.0713130 | 0.0567523 | 0.2213621 | 0.0218270 | 0 |
| R11_extreme_hr_rapid_drift | 0.0133005 | 0.0393761 | 0.0650731 | 0.0567143 | 0.2258216 | 0.0263965 | 0 |
| R12_combined_adversarial_stress | 0.0113076 | 0.0418436 | 0.0751729 | 0.0523157 | 0.2644495 | 0.0308505 | 0 |

## Regime means for prospective1

| Regime | Gain | gain_adj | light | motion | noise | spectrum | Guard failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R01_nominal_persistent | 0.0080513 | 0.0325059 | 0.0550185 | 0.0452117 | 0.2117835 | 0.0192737 | 0 |
| R02_dormant_light_return | 0.0074650 | 0.0331255 | 0.0571268 | 0.0476736 | 0.2222259 | 0.0204495 | 0 |
| R03_dormant_motion_return | 0.0071886 | 0.0337530 | 0.0547068 | 0.0511947 | 0.2300546 | 0.0206252 | 0 |
| R04_abrupt_aba_revisit | 0.0066674 | 0.0322414 | 0.0544924 | 0.0481638 | 0.2214776 | 0.0216186 | 0 |
| R05_multi_abc_revisit | 0.0094029 | 0.0352970 | 0.0575370 | 0.0490826 | 0.2242492 | 0.0208474 | 0 |
| R06_inband_harmonic_jamming | 0.0081191 | 0.0332478 | 0.0783550 | 0.0609093 | 0.2176214 | 0.0286559 | 0 |
| R07_high_heteroscedastic_noise | 0.0116172 | 0.0535555 | 0.0617665 | 0.0500334 | 0.3631959 | 0.0359999 | 0 |
| R08_strong_bursty_motion | 0.0083594 | 0.0333082 | 0.0626800 | 0.0461889 | 0.2160626 | 0.0219471 | 0 |
| R09_chromatic_camera_shift | 0.0093126 | 0.0354816 | 0.0585700 | 0.0470929 | 0.2266304 | 0.0214517 | 0 |
| R10_drifting_transfer_patterns | 0.0074682 | 0.0330846 | 0.0721625 | 0.0590810 | 0.2218446 | 0.0219322 | 0 |
| R11_extreme_hr_rapid_drift | 0.0130431 | 0.0384420 | 0.0574624 | 0.0511663 | 0.2199611 | 0.0229191 | 0 |
| R12_combined_adversarial_stress | 0.0110488 | 0.0397910 | 0.0743626 | 0.0570388 | 0.2489148 | 0.0277017 | 0 |

## Controls

The untouched starter and the standalone chrominance rate extractor leave the required callbacks unimplemented. A static loaded minimum-variance head uses one clip. The spectral eigenbeam uses a high-frequency noise estimate and ranks candidate directions. The strong change-point estimator shares the full spatial and spectral inference, drift adjustment and student compensation of the reference. It tracks one active camera, resetting when the optical setup changes. The additional multi-setup generalized least-squares control is the full independent implementation from Role B. It includes factor analysis, pulse notching, rank-four transfer updates and three iterations of trainer compensation. No control alters the fixed engine.

## Control results

| Control | Reward | Passed | gain | light | motion | noise | spectrum | Regimes over ≥2 caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 4/22 | — | — | — | — | — | — |
| standalone_bypass | 0.0 | 4/22 | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 5/22 | 0.2465855 | 0.5000781 | 0.4937675 | 0.3322583 | 0.2507038 | 12 |
| spectral_gevd | 0.0 | 6/22 | 0.2357056 | 1.7802573 | 1.2752782 | 0.2054481 | 0.6656328 | 12 |
| strong_competent_baseline | 0.0 | 15/22 | 0.0098975 | 0.2034018 | 0.1347876 | 0.2379720 | 0.0813846 | 4 |
| multisetup_gls | 0.0 | 19/22 | 0.0150725 | 0.0671823 | 0.0501639 | 0.2387869 | 0.0255534 | 1 |

Dashes indicate no proposal reached the grader. The count includes only numerical ceilings.

## Strong control by regime

| Regime | gain_adj | light | motion | noise | spectrum | Caps exceeded |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 0.0300639 | 0.0532443 | 0.0414495 | 0.2135574 | 0.0194359 | — |
| R02 | 0.0316305 | 0.0491449 | 0.0469924 | 0.2232654 | 0.0211221 | — |
| R03 | 0.0345879 | 0.0552827 | 0.0421967 | 0.2274265 | 0.0210664 | — |
| R04 | 0.0362939 | 0.3679856 | 0.2977812 | 0.2289121 | 0.1474680 | light, motion, spectrum |
| R05 | 0.0368481 | 0.6727120 | 0.4202611 | 0.2173151 | 0.2589757 | light, motion, spectrum |
| R06 | 0.0361154 | 0.0705517 | 0.0623981 | 0.2254555 | 0.0275551 | — |
| R07 | 0.0580886 | 0.0631139 | 0.0501236 | 0.3695228 | 0.0354276 | — |
| R08 | 0.0332850 | 0.0539513 | 0.0424151 | 0.2207068 | 0.0201356 | — |
| R09 | 0.0352621 | 0.4359641 | 0.0519536 | 0.2191845 | 0.1281601 | light, spectrum |
| R10 | 0.0332740 | 0.0713130 | 0.0567523 | 0.2213621 | 0.0218270 | — |
| R11 | 0.0393761 | 0.0650731 | 0.0567143 | 0.2258216 | 0.0263965 | — |
| R12 | 0.0436883 | 0.4824844 | 0.4484138 | 0.2631348 | 0.2490453 | light, motion, spectrum |

Run ./gate with the Harbor environment active to reproduce the checks. Raw JSON files are in repair/. The previous A report and configuration are in repair/previous/. No new native Harbor agent trial or frontier model trial was run in this pass.
