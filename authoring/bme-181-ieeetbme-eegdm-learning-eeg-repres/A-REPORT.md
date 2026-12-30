# Role A · Round 2 engineering report

## Verdict

All four final oracle runs earned 1.0. The replay earned 1.0 on the archived task and 0.0 on this one. The two-second smoother exceeded a quantitative ceiling in all four regimes. Each of the six controls earned 0.0. The slowest full oracle run had 5.24× time headroom. Pooled and worst-regime margins span 16.22% to 19.53%.

The previous Role B report was read in full before editing. That report and Role C's earlier report apply to Round 1. The new tests here are Role A tests. Independent reconstruction and review by Role B remain pending.

## Signal path and intervention

The offline task retains the class entry points, 512-double code, independent worker processes, diffusion scheduler, reverse operator and waveform decoder. The upstream mapping and license note are in PROVENANCE.md. In check_grounding.py, all seven shared methods matched the pinned upstream abstract syntax trees after removing docstrings. The harness fits the upstream patch embedder on an independent calibration bank, draws the corrupted target with q_sample, uses p_mean_variance in the unclipped reverse pass, and scores physical voltages after inv_pca_decoder. One run measures 192 independent 30-second records, 5,760 one-second patches and 9,216,000 clean scalp samples.

Round 1 allowed a relay transition independent of the realized continuous trajectory. Here the same motion and neural variables that produce each voltage also accumulate in two correlated front-end monitors. Thresholding their noisy readings jointly affects polarity and an irreversible transfer to a second lead bank. Both clocks can cause updates, including at repeated labels. Both monitors integrate through outages. The next episode's observations thus change the inferred distribution of the continuous state in the preceding episode. Even a correct Gaussian calculation before switching needs to account for selection after switching. Gain recovery also depends on the unobserved age, bank, view and contact configuration.

The oracle preserves view and bank information separately in 384 of the 512 numeric entries. It conditions candidate intervals, integrates the bivariate threshold regions and propagates the effect of each outcome on the first two moments. A renewal graph includes both clocks, bank, polarity and the intervening readout. Lag moments include edges across resets and the terminal observation imposes no extra switching evidence. These new hardware dynamics are synthetic stressors. The benchmark makes no patient-safety or clinical performance claims.

Scalp reference, subspace, probability transport, pairwise positive semidefiniteness, deterministic reuse, directional covariance responses, time and memory are hard checks. Full-record smoothing is explicitly allowed. The structural constraints and the isolated compact interface are the resource and conservation requirements. The worker checks sample child processes at response boundaries. A malicious submission could evade those samples between responses.

## Independent calculations

The small calibration checker enumerates paths, constructs dense measurement covariances on retained samples and integrates conditional truncated moments of the second monitor given the first. The long-record checker uses a stacked state precision and a separate log-domain forward and backward graph. Its real-line quadrature differs from the oracle's correlation-angle integration and derivatives. Both compare all of m, S, L and H. They cover four sparse calibrations, one reused code and one full record per regime. Maximum error across those checks was 4.284e-08 against the public 2e-5 tolerance. Two records per regime also test the directional susceptibility of the mean.

See results/r2/crosscheck.second.log for extra comparisons on five small and four full recordings, including a two-patch unrestricted clock program. The short-case dense oracle differences were below 6e-12, graph versus dense below 9e-11 and full graph versus oracle below 3e-8. Both starter and solved smoke checks passed. No reference implementation, scoring fixtures or hidden seeds appear in the public payload.

## Frozen runs

The dev seed was 15820391. The fresh validation seed 4004576946 was drawn after writing results/r2/frozen.sha256. The second run of each seed matches all scores, all families and every non-resource check detail exactly. Wall times include the verifier launcher. The workload runs on arm64 with two CPUs, a 3 GiB container cap, the four requested thread variables set to two at Docker launch and a single thread per numerical library during verification.

| Run | Reward | Passed | Wall s | Time factor | Sum peak RSS MiB | Cgroup peak MiB | Longest RPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev1 | 1.0 | 58/58 | 154.021 | 5.84× | 2290.70 | 1548.8 | 1.219s |
| dev2 | 1.0 | 58/58 | 142.389 | 6.32× | 2284.07 | 1542.7 | 0.995s |
| val1 | 1.0 | 58/58 | 171.846 | 5.24× | 2285.00 | 1549.8 | 1.189s |
| val2 | 1.0 | 58/58 | 142.911 | 6.30× | 2285.59 | 1546.6 | 1.124s |

## Dual ceilings

Margin is 100 × (1 − score / ceiling). The worst score is the largest of the four regime means after applying the specified roots. Every individual regime is checked. The two pilot logs show the acquisition pilot and then the balanced development workload. The four programs vary early transfer, late transfer, common excursions and opposed excursions. Each contains four independent runs of each of twelve acquisition strata, including rhythm shifts, sharp transients, erasures, shared motion, negative AR correlation, delay asymmetry, bimodal clocks, bridged channels, two diffusion levels, burst anisotropy and compound interference. The generator uses no rejection by score or oracle-based normalization.

| Metric | Scope | Ceiling | Dev | Margin | Validation | Margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| voltage | Pooled | 2.22 | 1.803461 | 18.76% | 1.840610 | 17.09% |
| voltage | Worst | 2.27 | 1.850862 | 18.46% | 1.875013 | 17.40% |
| detail | Pooled | 0.816 | 0.663634 | 18.67% | 0.676822 | 17.06% |
| detail | Worst | 0.837 | 0.681895 | 18.53% | 0.693179 | 17.18% |
| gap | Pooled | 2.38 | 1.933279 | 18.77% | 1.994055 | 16.22% |
| gap | Worst | 2.44 | 1.965458 | 19.45% | 2.039293 | 16.42% |
| spectrum | Pooled | 0.462 | 0.376109 | 18.59% | 0.385831 | 16.49% |
| spectrum | Worst | 0.478 | 0.387500 | 18.93% | 0.400163 | 16.28% |
| uncertainty | Pooled | 3.5 | 2.844526 | 18.73% | 2.912877 | 16.77% |
| uncertainty | Worst | 3.59 | 2.888824 | 19.53% | 2.973423 | 17.17% |

| Split | Program | Voltage | Detail | Gap | Spectrum | Uncertainty |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| dev | early_transfer | 1.79964 (20.72%) | 0.66149 (20.97%) | 1.94684 (20.21%) | 0.37339 (21.89%) | 2.84608 (20.72%) |
| dev | late_transfer | 1.75525 (22.68%) | 0.63970 (23.57%) | 1.87192 (23.28%) | 0.36399 (23.85%) | 2.75748 (23.19%) |
| dev | common_excursion | 1.80809 (20.35%) | 0.67145 (19.78%) | 1.94890 (20.13%) | 0.37956 (20.59%) | 2.88882 (19.53%) |
| dev | opposed_excursion | 1.85086 (18.46%) | 0.68189 (18.53%) | 1.96546 (19.45%) | 0.38750 (18.93%) | 2.88572 (19.62%) |
| val | early_transfer | 1.86106 (18.01%) | 0.68518 (18.14%) | 2.01030 (17.61%) | 0.38931 (18.56%) | 2.91187 (18.89%) |
| val | late_transfer | 1.79059 (21.12%) | 0.66135 (20.99%) | 1.95441 (19.90%) | 0.37472 (21.61%) | 2.81811 (21.50%) |
| val | common_excursion | 1.83577 (19.13%) | 0.66758 (20.24%) | 1.97221 (19.17%) | 0.37913 (20.68%) | 2.94811 (17.88%) |
| val | opposed_excursion | 1.87501 (17.40%) | 0.69318 (17.18%) | 2.03929 (16.42%) | 0.40016 (16.28%) | 2.97342 (17.17%) |

## Observed switch coverage

The standalone exposure audit replays the unchanged generator. It checks that the bank never returns to primary, all switches occur on renewals, age resets match expiry, gap samples are empty and clean voltages sum to zero. A switch borders an outage if at least one adjacent patch has no receiver observations. Every row contains 48 records with 576 seconds of complete receiver loss in total.

| Split | Program | Resets | Neural only | Simultaneous | Five-second bursts | Transfers | Transfers bordering outage | Polarity changes | Changes bordering outage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | early_transfer | 457 | 177 | 98 | 91 | 48 | 13 | 239 | 109 |
| dev | late_transfer | 438 | 160 | 117 | 112 | 26 | 7 | 211 | 90 |
| dev | common_excursion | 468 | 177 | 98 | 89 | 41 | 24 | 224 | 121 |
| dev | opposed_excursion | 455 | 172 | 106 | 96 | 42 | 21 | 239 | 116 |
| val | early_transfer | 454 | 169 | 109 | 92 | 47 | 19 | 217 | 108 |
| val | late_transfer | 452 | 173 | 111 | 95 | 19 | 6 | 219 | 108 |
| val | common_excursion | 468 | 185 | 97 | 85 | 41 | 16 | 239 | 115 |
| val | opposed_excursion | 472 | 184 | 99 | 86 | 45 | 12 | 245 | 129 |

## Adversarial controls

verify_replay.py reads the actual Round 1 Harbor session, reconstitutes the two method bodies on the archived prefixes and applies both follow-up patches to eeg_recovery.py. The three resulting files are byte-checked against a-controls/r1_winner and hashed in results/r2/replay.sha256. Identical files passed the archived independent verifier (82/82, 97.261 s, reward 1.0) and ran against the new model without an adapter.

The competent baseline tracks the new correlated thresholds, recovery profiles, delayed AR observations, both clocks, polarity, latch and uncertainty. It uses independent two-patch continuous windows with the exact stationary marginal at each restart. The static variant uses independent single-patch states. The standalone decoder treats all sources as absent and integrates the full target-only model. The open-loop control retains the correct prior joint switching rates conditional on labels and length but breaks dependence on the realized trajectory. The nop control leaves the starter unchanged.

| Control | Reward | Passed | Wall s | Regimes over limits | Voltage | Detail | Gap | Spectrum | Uncertainty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r1_winner | 0.0 | 24/58 | 73.664 | 4/4 | 3.80625 | 1.40895 | 2.92901 | 1.05177 | 10.01876 |
| strong_competent_baseline | 0.0 | 24/58 | 150.084 | 4/4 | 2.41315 | 0.88582 | 2.93262 | 0.49862 | 4.36743 |
| decoupled_or_static | 0.0 | 24/58 | 145.112 | 4/4 | 2.70439 | 0.99237 | 3.16994 | 0.56356 | 5.59840 |
| standalone_bypass | 0.0 | 24/58 | 142.713 | 4/4 | 2.88668 | 1.06390 | 2.87374 | 0.60512 | 5.37238 |
| nop | 0.0 | 9/45 | 16.060 | unscored |  — | — | — | — | — |
| open_loop | 0.0 | 50/58 | 135.952 | 0/4 | 1.82304 | 0.67101 | 1.94847 | 0.38090 | 2.87254 |

Every implemented estimator passed structural checks on all 192 records and the process and integrity checks. Each missed all four full-record posterior audits. The open-loop control met every quantitative ceiling but failed eight exact checks, including all four long-record audits. The pooled waveform scores alone would miss this dependency. The unmodified starter failed the span requirement before quantitative scoring. For the two primary controls, the individual ceiling violations are listed below.

| Control | Program | Voltage | Detail | Gap | Spectrum | Uncertainty | Over limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| r1_winner | early_transfer | 4.13403 | 1.52429 | 3.15593 | 1.16584 | 11.50608 | voltage, detail, gap, spectrum, uncertainty |
| r1_winner | late_transfer | 3.25576 | 1.19588 | 2.62517 | 0.86664 | 7.52878 | voltage, detail, gap, spectrum, uncertainty |
| r1_winner | common_excursion | 3.89324 | 1.45759 | 2.90914 | 1.07785 | 10.38369 | voltage, detail, gap, spectrum, uncertainty |
| r1_winner | opposed_excursion | 3.94197 | 1.45805 | 3.02579 | 1.09674 | 10.65648 | voltage, detail, gap, spectrum, uncertainty |
| strong_competent_baseline | early_transfer | 2.37396 | 0.87170 | 2.89812 | 0.49056 | 4.27981 | voltage, detail, gap, spectrum, uncertainty |
| strong_competent_baseline | late_transfer | 2.40900 | 0.87636 | 2.93632 | 0.48967 | 4.36884 | voltage, detail, gap, spectrum, uncertainty |
| strong_competent_baseline | common_excursion | 2.39397 | 0.88726 | 2.89298 | 0.49926 | 4.36117 | voltage, detail, gap, spectrum, uncertainty |
| strong_competent_baseline | opposed_excursion | 2.47565 | 0.90797 | 3.00306 | 0.51500 | 4.45991 | voltage, detail, gap, spectrum, uncertainty |

## Audit trail

The full Docker logs and JSON results, frozen manifest, pilot measurements and reproduction instructions are in results/r2. Run python3 report.py to verify the evidence and regenerate this report. The public handoff contains only the public scope and nine file digests. The task tree has no symlinks or archives. A string scan checks both the public files and the hidden tests for project names, account names, paths, mirror addresses and URLs. The source citation and repository information stay private.
