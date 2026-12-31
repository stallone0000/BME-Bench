# Role A repair report

The original Role B verifier and all eight final oracle runs passed 86/86. Four controls scored zero. The three seed sets beyond development each contribute 192 different clips. Across these sets the most restrictive margin for each of the six metrics falls in the 15%–24% band. This claim concerns the hardest observed measurement per axis across the sets. It does not hold for every metric on every draw. On the independent confirmation draw, quiet fidelity, spectral offset and modulation are in band. Pooled wheeze, crackle and interference have 38.7%, 39.9% and 32.4% headroom. All values, including the wider margins, appear below.

## What runs

The grading path starts with actual signed 48 kHz stereo pressure samples and an independently timed 4 kHz scope recording. It ends with the adapted source feature map. All recordings are synthetic. The 12 physical regimes each have 16 paired clips, including both event types separately and together, plus negative cases. No patients, proprietary weights, training, network, or GPU are involved. This measures a research signal chain and does not establish clinical safety or diagnostic accuracy.

The fixed pipeline dispatches through the two edited upstream classes. Recording.align applies the manuscript alignment through the adapted low-pass and resampling helpers. The recovered phone, recorded contact and scope enter the repeat, fade and Kaldi bank. The verifier independently loads the frozen reference, constructs both event-bearing and event-free targets, and executes the upstream frequency transform on the source with exposure 0.8. Source centering and sample variance, target moments and affine rendering remain in the path. The grader compares the rendered maps and checks the phone row is unchanged. The four integration checks cover reference hashes, fixed workspace files, and executable edits with intact methods and signatures in each class. See PROVENANCE.md for the paper and source crosswalk.

## Repairs

1. The oracle considers all 1,573 subsets of two through five echoes among lags 1–12, always including direct lag zero. It fits regularized normal equations, then compares short-listed models with blockwise gain fluctuations and a model-volume penalty. The acoustic delay convention reaches 3 ms.
2. Near-proportional microphone intervals estimate leakage and the breath spectrum. A symmetric inverse spectral filter with a noise floor, joint raw and whitened support evidence, cubic splines with adaptive curvature-change regularization, and feedback inversion recover the event-bearing breath. The refit corrects for the noncommutation of moving gains with filtering. No fixed AR coefficients, broadband excitation assumption or median excursion clamp remains.
3. A fixed white-noise calibration through the installed feature operator estimates the log-bank response, scatter and median displacement. The solver separates the shared respiratory envelope from a robustly smoothed spectral continuum, screens persistent lines and transient bursts, and includes conditional innovation variance in missing cells. It uses physical frequency ranges, with no fixed phantom roll-off, learned case profile or fixed variance blend.
4. The contract documents timing, latency, windowing, gain, RMS, pre-gating level, excitation limits, motion, stability, contact and sensor budgets, event occupancy and frequency ranges, and determinism tolerance. Band-limited friction and sustained harmonics remain in the tests.

## Independent regression and calibration

The final solver passed the archived original verifier at its original ceilings on the original seed, including all 86 checks. This is a Docker replay of Role B's tests. A fresh Role B review is still required. The original report and status remain historical. Only the two numeric ceiling dictionaries differ between the frozen original and current verifier. The generator, masks, events, worker, measurement code, reference hashes and binary decision are unchanged.


| Error | Original pooled result / cap | Original worst result / cap |
|---|---|---|
| Wheeze | 0.019177 / 0.0650 | 0.034562 / 0.1012 |
| Crackle | 0.021186 / 0.0422 | 0.046369 / 0.0520 |
| Interference | 0.044547 / 0.0748 | 0.065109 / 0.0910 |
| Quiet | 0.008589 / 0.0450 | 0.010799 / 0.0650 |
| Offset | 0.047818 / 0.1075 | 0.081199 / 0.1750 |
| Modulation | 0.032666 / 0.0760 | 0.041523 / 0.0865 |

All six pooled ceilings were tightened. The crackle regime cap moved from 0.0520 to 0.0580 to allow for short event overlap. Interference moved from 0.0910 to 0.0975 per regime to cover uncertainty when the useful reference bandwidth is narrow. The other four regime ceilings were tightened.

Exploratory measurements used the original suite and additional development draws (30301–30303, see repair/cal5/run.log). The first new master seed 170961150 passed 86/86 but left only 13.8% pooled wheeze and 8.5% pooled interference margin under preliminary limits. It is retained as calibration evidence under repair/preflight. An alternative amplitude-dependent motion penalty increased error on this draw and was discarded. The solver that passed the original B test was retained. The revised table covers sampling variation in event overlap and excitation. Another pilot (2947582401) passed, but its worst interference margin was only 13.5% and pooled event margins were above 30%. An audit also found a repeated numeric replacement in an intermediate verifier table. The ceiling writer now uses positional replacements, and audit.py checks all 12 values against the contract. Pilot results are excluded from final certification.

Two more seeds were drawn together after freezing the solver and pooled limits. Both passed all 86 checks twice. The second had 14.0% worst-regime modulation margin at 0.0590. The only subsequent change was the regime modulation ceiling to 0.0625. The prior limits are in repair/raw, with pre-adjustment runs in `repair/lock_*`. A and B are unseen by the solver, but informed this final guardrail. A third confirmation seed was drawn after the last ceiling adjustment. All three use 192 independent clips each. The verifier code is identical across all final suites. Only the master seed changes. No clips were selected, rejected or reordered based on scores.

## Final oracle margins

The least-room column reports the smallest margin across all three suites for each metric, without averaging away difficult draws. Individual draws can have wider margins, especially on the sparse event masks. Headroom is 100 × (1 − error / ceiling). Pooled means use eligible clips. Worst is the maximum of the 12 regime means for that metric. Both locks apply independently. The tighter lock gives the binding margin of each axis. Percentages below are descriptive and never used for the decision.

### Binding margins across the three new seed sets

| Error | A | B | Confirmation | Least room |
|---|---|---|---|---|
| Wheeze | 20.49% | 30.89% | 38.72% | 20.49% |
| Crackle | 16.21% | 34.44% | 39.89% | 16.21% |
| Interference | 16.71% | 29.25% | 32.44% | 16.71% |
| Quiet | 20.25% | 17.64% | 23.22% | 17.64% |
| Offset | 20.23% | 18.48% | 20.38% | 18.48% |
| Modulation | 15.90% | 18.84% | 18.63% | 15.90% |

### Development, master seed 20260303

| Error | Pooled | Cap | Room | Worst | Cap | Room | Binding |
|---|---|---|---|---|---|---|---|
| Wheeze | 0.019177 | 0.0262 | 26.80% | 0.034562 | 0.0520 | 33.53% | 26.80% |
| Crackle | 0.021186 | 0.0286 | 25.92% | 0.046369 | 0.0580 | 20.05% | 20.05% |
| Interference | 0.044547 | 0.0618 | 27.92% | 0.065109 | 0.0975 | 33.22% | 27.92% |
| Quiet | 0.008589 | 0.0111 | 22.62% | 0.010799 | 0.0143 | 24.48% | 22.62% |
| Offset | 0.047818 | 0.0599 | 20.17% | 0.081199 | 0.1000 | 18.80% | 18.80% |
| Modulation | 0.032666 | 0.0410 | 20.33% | 0.041523 | 0.0625 | 33.56% | 20.33% |

| Regime | Wheeze | Crackle | Interference | Quiet | Offset | Modulation |
|---|---|---|---|---|---|---|
| R01_nominal_balanced | 0.009416 | 0.007455 | 0.028552 | 0.007670 | 0.037860 | 0.022545 |
| R02_high_lung_leakage | 0.026209 | 0.019926 | 0.041510 | 0.007998 | 0.041254 | 0.027168 |
| R03_fast_channel_modulation | 0.034562 | 0.028042 | 0.060451 | 0.008573 | 0.041391 | 0.028463 |
| R04_dense_long_multipath | 0.016565 | 0.027733 | 0.055931 | 0.008462 | 0.046952 | 0.034366 |
| R05_severe_voiced_interference | 0.019580 | 0.028793 | 0.052542 | 0.008513 | 0.035141 | 0.032101 |
| R06_broadband_friction_bursts | 0.015933 | 0.015195 | 0.030575 | 0.008755 | 0.041030 | 0.034532 |
| R07_sustained_harmonic_wheezes | 0.021284 | 0.018763 | 0.034776 | 0.007281 | 0.081199 | 0.041523 |
| R08_dense_coarse_crackles | 0.014761 | 0.011395 | 0.036159 | 0.008062 | 0.045454 | 0.028644 |
| R09_low_gain_high_hf_noise | 0.018074 | 0.014310 | 0.043804 | 0.010799 | 0.053568 | 0.035157 |
| R10_high_gain_strong_cardiac | 0.006096 | 0.008526 | 0.024576 | 0.007014 | 0.039893 | 0.031101 |
| R11_combined_leakage_fast_mod | 0.015492 | 0.046369 | 0.060577 | 0.009497 | 0.056183 | 0.035878 |
| R12_full_clinical_stress | 0.029925 | 0.026028 | 0.065109 | 0.010442 | 0.053891 | 0.040513 |

### A, master seed 1865889967

| Error | Pooled | Cap | Room | Worst | Cap | Room | Binding |
|---|---|---|---|---|---|---|---|
| Wheeze | 0.020832 | 0.0262 | 20.49% | 0.039106 | 0.0520 | 24.80% | 20.49% |
| Crackle | 0.022704 | 0.0286 | 20.62% | 0.048600 | 0.0580 | 16.21% | 16.21% |
| Interference | 0.046562 | 0.0618 | 24.66% | 0.081211 | 0.0975 | 16.71% | 16.71% |
| Quiet | 0.008852 | 0.0111 | 20.25% | 0.010943 | 0.0143 | 23.48% | 20.25% |
| Offset | 0.047780 | 0.0599 | 20.23% | 0.064004 | 0.1000 | 36.00% | 20.23% |
| Modulation | 0.034481 | 0.0410 | 15.90% | 0.049792 | 0.0625 | 20.33% | 15.90% |

| Regime | Wheeze | Crackle | Interference | Quiet | Offset | Modulation |
|---|---|---|---|---|---|---|
| R01_nominal_balanced | 0.013338 | 0.010259 | 0.023888 | 0.007302 | 0.037570 | 0.026063 |
| R02_high_lung_leakage | 0.027663 | 0.018930 | 0.040141 | 0.008407 | 0.047207 | 0.028930 |
| R03_fast_channel_modulation | 0.026309 | 0.031753 | 0.066807 | 0.009623 | 0.046547 | 0.032252 |
| R04_dense_long_multipath | 0.026603 | 0.025056 | 0.081211 | 0.009264 | 0.052807 | 0.028745 |
| R05_severe_voiced_interference | 0.039106 | 0.031772 | 0.060356 | 0.010003 | 0.039910 | 0.031825 |
| R06_broadband_friction_bursts | 0.012497 | 0.015558 | 0.031816 | 0.008337 | 0.054367 | 0.031745 |
| R07_sustained_harmonic_wheezes | 0.007341 | 0.012948 | 0.023876 | 0.007044 | 0.064004 | 0.039019 |
| R08_dense_coarse_crackles | 0.012033 | 0.013742 | 0.026181 | 0.007929 | 0.039215 | 0.029454 |
| R09_low_gain_high_hf_noise | 0.012866 | 0.019790 | 0.044309 | 0.010943 | 0.046304 | 0.041826 |
| R10_high_gain_strong_cardiac | 0.021507 | 0.019723 | 0.046778 | 0.008526 | 0.045529 | 0.041365 |
| R11_combined_leakage_fast_mod | 0.020959 | 0.048600 | 0.068721 | 0.009560 | 0.043010 | 0.032751 |
| R12_full_clinical_stress | 0.029791 | 0.021403 | 0.044659 | 0.009288 | 0.056888 | 0.049792 |

### B, master seed 2333315779

| Error | Pooled | Cap | Room | Worst | Cap | Room | Binding |
|---|---|---|---|---|---|---|---|
| Wheeze | 0.018107 | 0.0262 | 30.89% | 0.028833 | 0.0520 | 44.55% | 30.89% |
| Crackle | 0.018751 | 0.0286 | 34.44% | 0.030745 | 0.0580 | 46.99% | 34.44% |
| Interference | 0.043336 | 0.0618 | 29.88% | 0.068983 | 0.0975 | 29.25% | 29.25% |
| Quiet | 0.008478 | 0.0111 | 23.62% | 0.011778 | 0.0143 | 17.64% | 17.64% |
| Offset | 0.048831 | 0.0599 | 18.48% | 0.063453 | 0.1000 | 36.55% | 18.48% |
| Modulation | 0.032751 | 0.0410 | 20.12% | 0.050722 | 0.0625 | 18.84% | 18.84% |

| Regime | Wheeze | Crackle | Interference | Quiet | Offset | Modulation |
|---|---|---|---|---|---|---|
| R01_nominal_balanced | 0.008676 | 0.007180 | 0.018388 | 0.007658 | 0.035395 | 0.023139 |
| R02_high_lung_leakage | 0.018564 | 0.018426 | 0.041850 | 0.008343 | 0.045800 | 0.030592 |
| R03_fast_channel_modulation | 0.022393 | 0.019799 | 0.068983 | 0.008824 | 0.058405 | 0.035747 |
| R04_dense_long_multipath | 0.020408 | 0.030398 | 0.052062 | 0.008553 | 0.034932 | 0.027470 |
| R05_severe_voiced_interference | 0.016682 | 0.017682 | 0.045141 | 0.007610 | 0.045453 | 0.026343 |
| R06_broadband_friction_bursts | 0.010092 | 0.017292 | 0.035525 | 0.008033 | 0.038274 | 0.024217 |
| R07_sustained_harmonic_wheezes | 0.014295 | 0.013398 | 0.030647 | 0.007671 | 0.062292 | 0.035536 |
| R08_dense_coarse_crackles | 0.011747 | 0.012288 | 0.020146 | 0.006893 | 0.044754 | 0.025236 |
| R09_low_gain_high_hf_noise | 0.028266 | 0.030745 | 0.066392 | 0.011778 | 0.057734 | 0.035383 |
| R10_high_gain_strong_cardiac | 0.007157 | 0.009991 | 0.022274 | 0.007332 | 0.043054 | 0.034910 |
| R11_combined_leakage_fast_mod | 0.028833 | 0.028472 | 0.054556 | 0.010023 | 0.056433 | 0.043714 |
| R12_full_clinical_stress | 0.027386 | 0.018531 | 0.064069 | 0.009022 | 0.063453 | 0.050722 |

### Confirmation, master seed 3065637329

| Error | Pooled | Cap | Room | Worst | Cap | Room | Binding |
|---|---|---|---|---|---|---|---|
| Wheeze | 0.016055 | 0.0262 | 38.72% | 0.028685 | 0.0520 | 44.84% | 38.72% |
| Crackle | 0.017191 | 0.0286 | 39.89% | 0.030675 | 0.0580 | 47.11% | 39.89% |
| Interference | 0.041751 | 0.0618 | 32.44% | 0.061877 | 0.0975 | 36.54% | 32.44% |
| Quiet | 0.008522 | 0.0111 | 23.22% | 0.010374 | 0.0143 | 27.45% | 23.22% |
| Offset | 0.047693 | 0.0599 | 20.38% | 0.058618 | 0.1000 | 41.38% | 20.38% |
| Modulation | 0.033360 | 0.0410 | 18.63% | 0.050639 | 0.0625 | 18.98% | 18.63% |

| Regime | Wheeze | Crackle | Interference | Quiet | Offset | Modulation |
|---|---|---|---|---|---|---|
| R01_nominal_balanced | 0.010705 | 0.007735 | 0.014941 | 0.007286 | 0.046112 | 0.029480 |
| R02_high_lung_leakage | 0.012311 | 0.018950 | 0.051712 | 0.008570 | 0.048833 | 0.032101 |
| R03_fast_channel_modulation | 0.012674 | 0.019404 | 0.043233 | 0.008318 | 0.047230 | 0.027516 |
| R04_dense_long_multipath | 0.028685 | 0.030675 | 0.049802 | 0.008767 | 0.041300 | 0.027362 |
| R05_severe_voiced_interference | 0.025324 | 0.026878 | 0.049056 | 0.009924 | 0.041461 | 0.028253 |
| R06_broadband_friction_bursts | 0.010765 | 0.015576 | 0.028609 | 0.007701 | 0.042746 | 0.025943 |
| R07_sustained_harmonic_wheezes | 0.008376 | 0.007105 | 0.028219 | 0.007114 | 0.055079 | 0.034550 |
| R08_dense_coarse_crackles | 0.017395 | 0.016039 | 0.027025 | 0.008682 | 0.058618 | 0.032885 |
| R09_low_gain_high_hf_noise | 0.020332 | 0.014581 | 0.052106 | 0.010374 | 0.044318 | 0.031638 |
| R10_high_gain_strong_cardiac | 0.014393 | 0.015274 | 0.032879 | 0.008092 | 0.055100 | 0.042083 |
| R11_combined_leakage_fast_mod | 0.021326 | 0.016674 | 0.061549 | 0.008690 | 0.038896 | 0.037870 |
| R12_full_clinical_stress | 0.012222 | 0.015647 | 0.061877 | 0.008749 | 0.052629 | 0.050639 |

## Execution and controls

Each run used the authorized ARM64 CPU image and two-CPU Docker limit with a 3 GiB cgroup cap and no network. Each candidate starts in a fresh container. Wall time covers test.sh, including startup. Memory is peak for the whole container. The harness supplies only the two recorded input arrays to the worker. Both starter and solved smoke tests passed. The audit verified the same nine environment hashes under /workspace and /opt/reference before editing. No trials share solver memory. Each pair has identical full-precision pooled and per-regime results, with 192 valid outputs and norm ratios per run, exact repeat matches across fresh workers, and a passing pure-quiet boundary. All eight discrete checks pass in every oracle run.

| Run | Checks passed | Reward | Seconds | MiB | Regimes over ≥2 numeric limits |
|---|---|---|---|---|---|
| dev1 | 86/86 | 1.0 | 80.929 | 741.6 | 0 |
| dev2 | 86/86 | 1.0 | 80.677 | 742.9 | 0 |
| unseen1 | 86/86 | 1.0 | 88.484 | 733.5 | 0 |
| unseen2 | 86/86 | 1.0 | 81.673 | 741.8 | 0 |
| second1 | 86/86 | 1.0 | 74.310 | 748.8 | 0 |
| second2 | 86/86 | 1.0 | 83.705 | 745.0 | 0 |
| confirm1 | 86/86 | 1.0 | 84.134 | 736.5 | 0 |
| confirm2 | 86/86 | 1.0 | 80.354 | 743.1 | 0 |
| nop | 5/86 | 0.0 | 55.660 | 716.3 | 12 |
| standalone_bypass | 5/86 | 0.0 | 56.386 | 716.1 | 12 |
| decoupled_or_static | 6/86 | 0.0 | 73.986 | 717.0 | 12 |
| strong_competent_baseline | 21/86 | 0.0 | 118.799 | 720.6 | 12 |
| finalOriginal | 86/86 | 1.0 | 79.773 | 740.7 | 0 |

| Control, pooled | Wheeze | Crackle | Interference | Quiet | Offset | Modulation |
|---|---|---|---|---|---|---|
| nop | 1.483264 | 1.416279 | 4.492642 | 0.090280 | 1.399458 | 1.037135 |
| standalone_bypass | 1.483264 | 1.416279 | 4.492642 | 0.090280 | 1.399458 | 1.037135 |
| decoupled_or_static | 0.258279 | 0.254189 | 0.490575 | 0.194539 | 0.484611 | 0.336321 |
| strong_competent_baseline | 0.110104 | 0.105920 | 0.266779 | 0.024015 | 0.107746 | 0.057312 |

| Strong baseline by regime | Wheeze | Crackle | Interference | Quiet | Offset | Modulation |
|---|---|---|---|---|---|---|
| R01_nominal_balanced | 0.077320 | 0.058812 | 0.265308 | 0.020877 | 0.091448 | 0.042542 |
| R02_high_lung_leakage | 0.101229 | 0.131629 | 0.260889 | 0.023651 | 0.074547 | 0.047618 |
| R03_fast_channel_modulation | 0.130800 | 0.076476 | 0.292934 | 0.021861 | 0.095765 | 0.062427 |
| R04_dense_long_multipath | 0.107655 | 0.127073 | 0.262300 | 0.020619 | 0.105452 | 0.052918 |
| R05_severe_voiced_interference | 0.123005 | 0.094979 | 0.253488 | 0.023040 | 0.099994 | 0.054855 |
| R06_broadband_friction_bursts | 0.136358 | 0.092239 | 0.263899 | 0.022677 | 0.101218 | 0.061988 |
| R07_sustained_harmonic_wheezes | 0.123761 | 0.154445 | 0.265466 | 0.026455 | 0.144344 | 0.064990 |
| R08_dense_coarse_crackles | 0.088560 | 0.096017 | 0.266211 | 0.024910 | 0.085481 | 0.049300 |
| R09_low_gain_high_hf_noise | 0.106051 | 0.103062 | 0.254085 | 0.023265 | 0.114646 | 0.062511 |
| R10_high_gain_strong_cardiac | 0.069814 | 0.086938 | 0.243043 | 0.021341 | 0.106538 | 0.055158 |
| R11_combined_leakage_fast_mod | 0.103702 | 0.125320 | 0.289207 | 0.028892 | 0.126692 | 0.068265 |
| R12_full_clinical_stress | 0.142302 | 0.131986 | 0.284513 | 0.030589 | 0.146825 | 0.065177 |

The untouched starter and the independent executable both fail the executable-edit checks. The bypass performs its own FIR separation and feature extraction on a private smoke, but the verifier only runs the integrated workspace. The initial strong control failed the isolated quiet probe. Its final version detects near proportionality and retains the observation in the absence of external excitation. The static control uses aligned least squares and unmasked moments. The strong control estimates quiet leakage and whitening, performs overlapping multiscale Hann-weighted robust ridge fitting over all 13 lags, iteratively removes lung leakage, and masks lines and impulses in calibrated feature space. It exceeds at least two numerical limits in 12 regimes. This count ignores integrity, resource and norm failures.

The slowest final repeated verification took 88.484 s. Peak cgroup usage was 748.8 MiB across the final oracle runs. The configured 600 s timeout gives 6.78× coverage. Exact JSON results, timings, seed, frozen checksums and the original verifier are in repair/. To replay, run repair/lock from this private directory, then ./verify.sh with dev, unseen, second, confirm, original or a control name. Final evidence uses the `cert_` directory prefix, apart from finalOriginal. Rebuilds retain the seeds in repair/locked/seeds and repair/locked/confirmation. PUBLIC-HANDOFF.md covers every public file.
