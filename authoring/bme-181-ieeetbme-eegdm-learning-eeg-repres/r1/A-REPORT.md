# Role A · Round 1 engineering report

## Scope and evidence

This is an offline EEG restoration experiment on a synthetic phantom, T01_BSP on the CPU neuro-signal stack. The earlier B and C reports were read in full. They covered the archived version. This report documents the new Role A tests. Independent Role B verification is still required.

The official upstream checkout and paper mapping are in PROVENANCE.md. The same two class methods, frozen prefixes, 512-double channel, worker protocol and reverse diffusion code remain in use. An independent 8-second calibration bank goes through PCAEmbedder.pca_encoder. GaussianDiffusion.q_sample generates the corrupted target. The source and target workers execute the submitted class methods independently. The verifier runs hash-checked upstream code for p_mean_variance, the unclipped clean reconstruction and inv_pca_decoder with physical scale. The simulator supplies three simultaneous impaired views of 8 leads sampled at 200 Hz. One suite contains 240 independent 30-second recordings, 7,200 patches and 11,520,000 clean scalp samples.

## Structural change

The old estimator discarded each patch's artifact vector after projecting it out. The new 16-dimensional standardized state carries the neural and motion coordinates jointly through up to four consecutive transitions with changing rotation, damping and correlated innovations. Either dwell expiry irreversibly resets that state. A separate polarity relay remembers contact history across neural renewals. Polarity acts upstream of additive interference. Two-second all-view losses interrupt the bursts. The present signal can therefore depend on earlier artifact evidence, later observations and relay history even when its own source packet is absent.

The reference retains 64 data-dependent linear statistics per patch and reconstructs the quadratic terms from calibration. It considers each episode length with Gaussian filtering and smoothing, sums over renewal events with relay and both remaining durations, and combines within-episode and cross-reset covariances. Terminal episodes are censored. The checks include scalp reference, subspace, joint countdown mass, positive semidefinite pair blocks, directional perturbations, replay and code reuse. Both stages run under the memory and time limits, with offline access to the full recording explicitly allowed.

The initial pilot showed that the two-patch model could meet aggregate limits while missing precise moments. The final acquisition stresses longer bursts under repeated receiver loss. Five dual limits cover voltage, first differences, outage voltage, rhythm power and joint uncertainty. Timing moved from a noisy realized Brier average to a hard posterior check on every cell in one full record per regime. The independent checker uses full segment covariance integrals and a per-patch recursion with explicit age. Four further probes sum complete paths and condition in measurement space for mean, covariance, adjacent cross-covariance and timing. See a-verifier/clocks.py and a-verifier/audit.py. The separate dense_check.py run covers five more cases, including two patches with unrestricted clock tables. Both starter and solved smoke checks passed. The final separate dense check had maximum absolute error below 4.2e-11. The full-record clock checks on dev and validation had maximum absolute error below 8.2e-11.

The twelve exposures cover calibrated rhythms, sharp transients, positive correlated gaps, stronger shared motion, negative correlation, large delays, synchronized expiry, bridged channels, more heavily corrupted targets, lower corruption, anisotropic bursts and compound interference. Scored recordings place two missing seconds every five seconds. The hidden drives retain their stochastic, coupled renewals during these intervals. Trial selection is independent of the realized outcome.

## Docker runs

Dev seed **32792411**, fresh validation seed **3484828098**. The seed draw followed the file and threshold freeze. The new seed changes the simulator, edge fixtures, calibration and perturbation streams. All reported repetitions match exactly on all 60 individual scores, pooled results, check outcomes and non-resource details. No score is normalized to the oracle.

| Run | Reward | Checks | Test wall s | Timeout factor | RSS MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 127/127 | 75.927 | 11.85× | 1931.86 | 1199.7 |
| dev2 | 1.0 | 127/127 | 91.063 | 9.88× | 1931.78 | 1226.7 |
| val1 | 1.0 | 127/127 | 76.223 | 11.81× | 1931.35 | 1210.2 |
| val2 | 1.0 | 127/127 | 100.008 | 9.00× | 1931.60 | 1208.7 |
 
## Dual ceilings

Headroom is 100 × (1 − score / ceiling). The two binding values are the pooled score and the largest of the twelve regime scores for each axis. Each regime must independently meet the same per-regime ceiling. Easier individual cells can have more margin. All individual values follow below. Across both suites, the largest such nonbinding margin is 38.1% for the uncertainty of the development compound regime. The per-axis worst regime and pooled limits both stay within the requested 15–24% interval. Hard equality, conservation and tolerance checks use pass counts separately.

| Metric | Lock | Ceiling | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|
| voltage | pooled | 2.14 | 1.683652 | 21.32% | 1.685323 | 21.25% |
| voltage | max_regime | 2.34 | 1.848804 | 20.99% | 1.886514 | 19.38% |
| detail | pooled | 0.786 | 0.618235 | 21.34% | 0.621301 | 20.95% |
| detail | max_regime | 0.866 | 0.675658 | 21.98% | 0.695194 | 19.72% |
| gap | pooled | 2.96 | 2.306948 | 22.06% | 2.312865 | 21.86% |
| gap | max_regime | 3.28 | 2.548500 | 22.30% | 2.684263 | 18.16% |
| spectrum | pooled | 0.487 | 0.379829 | 22.01% | 0.384991 | 20.95% |
| spectrum | max_regime | 0.53 | 0.407716 | 23.07% | 0.425260 | 19.76% |
| uncertainty | pooled | 2.68 | 2.114473 | 21.10% | 2.095685 | 21.80% |
| uncertainty | max_regime | 2.98 | 2.411866 | 19.06% | 2.408928 | 19.16% |

### Dev

| Case | voltage | detail | gap | spectrum | uncertainty |
|---|---:|---:|---:|---:|---:|
| R01_alpha_beta_coupled_clocks | 1.56895 | 0.58853 | 2.14902 | 0.36841 | 1.97173 |
| R02_interictal_sharp_spikes | 1.84880 | 0.67566 | 2.54850 | 0.40772 | 2.41187 |
| R03_heavy_temporal_erasure_ar1 | 1.61544 | 0.59216 | 2.21565 | 0.36400 | 2.02675 |
| R04_strong_shared_eog_emg | 1.64231 | 0.59791 | 2.27992 | 0.34967 | 2.04609 |
| R05_negative_ar1_odd_even_gaps | 1.69233 | 0.62847 | 2.34383 | 0.38892 | 2.11708 |
| R06_large_asymmetric_delays | 1.67767 | 0.61236 | 2.28661 | 0.39632 | 2.14119 |
| R07_simultaneous_clock_expiry | 1.71698 | 0.63316 | 2.29471 | 0.38466 | 2.17314 |
| R08_bridged_lead_mixing | 1.67141 | 0.61192 | 2.29393 | 0.37115 | 2.13743 |
| R09_high_diffusion_t_source_fusion | 1.82252 | 0.66051 | 2.49395 | 0.40016 | 2.19594 |
| R10_low_diffusion_t_noise_weight | 1.71926 | 0.63497 | 2.33204 | 0.39764 | 2.19294 |
| R11_anisotropic_burst_suppression | 1.73178 | 0.62919 | 2.39880 | 0.37703 | 2.11486 |
| R12_full_compound_stress | 1.49635 | 0.55396 | 2.04644 | 0.35228 | 1.84466 |

### Unseen

| Case | voltage | detail | gap | spectrum | uncertainty |
|---|---:|---:|---:|---:|---:|
| R01_alpha_beta_coupled_clocks | 1.74166 | 0.64797 | 2.44336 | 0.39460 | 2.11510 |
| R02_interictal_sharp_spikes | 1.76564 | 0.64006 | 2.40539 | 0.41835 | 2.19583 |
| R03_heavy_temporal_erasure_ar1 | 1.53066 | 0.57248 | 2.09726 | 0.33735 | 1.94442 |
| R04_strong_shared_eog_emg | 1.69121 | 0.63090 | 2.37669 | 0.36221 | 1.98505 |
| R05_negative_ar1_odd_even_gaps | 1.68411 | 0.62225 | 2.32392 | 0.38912 | 2.07166 |
| R06_large_asymmetric_delays | 1.65570 | 0.60148 | 2.22298 | 0.38136 | 2.03663 |
| R07_simultaneous_clock_expiry | 1.70614 | 0.62742 | 2.26243 | 0.38920 | 2.20160 |
| R08_bridged_lead_mixing | 1.68352 | 0.62494 | 2.34936 | 0.37771 | 2.05944 |
| R09_high_diffusion_t_source_fusion | 1.88651 | 0.69519 | 2.68426 | 0.42526 | 2.40893 |
| R10_low_diffusion_t_noise_weight | 1.59225 | 0.58747 | 2.10053 | 0.37855 | 2.09113 |
| R11_anisotropic_burst_suppression | 1.75318 | 0.64159 | 2.42854 | 0.41496 | 2.15364 |
| R12_full_compound_stress | 1.53329 | 0.56385 | 2.05965 | 0.35121 | 1.88480 |

## Negative controls

The original two patch hunks were recovered from the successful trial, preserved beside the reconstructed files under a-controls/r0_winner and installed unchanged in every replay. verify_replay.py validates them against the raw session. The exact file digests are in results/r1/winner.sha256. The archived run passed 125/125 and earned 1.0. On the new task it still passed the worker, physical invariant and perturbation checks. It failed the quantitative and posterior checks. The two-patch baseline retains exact correlated observation statistics, polarity, renewal probabilities, full-record evidence and posterior pair moments under a model that restarts continuous tracking every two patches. The static control restarts every patch. The independent client runs the complete solution outside the submission modules. The untouched control leaves the starter in place. Neither off-path run reaches quantitative scoring because the workspace prediction violates the required span.

| Control | Pass / total | Reward | Failed families | Regimes missing ≥2 axes |
|---|---:|---:|---|---:|
| r0_winner | 46/127 | 0.0 | F08, F09, F05, F06 | 12 |
| strong_competent_baseline | 53/127 | 0.0 | F08, F09, F05, F06 | 11 |
| decoupled_or_static | 46/127 | 0.0 | F08, F09, F05, F06 | 12 |
| standalone_bypass | 7/91 | 0.0 | F02, F08, F03, F05, F06 | unscored |
| nop | 7/91 | 0.0 | F02, F08, F03, F05, F06 | unscored |

### Control pooled scores

| Case | voltage | detail | gap | spectrum | uncertainty |
|---|---:|---:|---:|---:|---:|
| r0_winner | 6.63722 | 2.44389 | 3.72853 | 0.60930 | 22.86696 |
| strong_competent_baseline | 2.42881 | 0.89359 | 3.54923 | 0.55717 | 3.20752 |
| decoupled_or_static | 2.55928 | 0.94114 | 3.72575 | 0.59316 | 3.61651 |

### Two-patch control by regime

| Case | voltage | detail | gap | spectrum | uncertainty |
|---|---:|---:|---:|---:|---:|
| R01_alpha_beta_coupled_clocks | 2.41340 | 0.91416 | 3.54416 | 0.56767 | 3.20148 |
| R02_interictal_sharp_spikes | 2.37951 | 0.87396 | 3.41609 | 0.55848 | 3.24267 |
| R03_heavy_temporal_erasure_ar1 | 2.36467 | 0.86467 | 3.47601 | 0.54996 | 3.10542 |
| R04_strong_shared_eog_emg | 2.36775 | 0.86316 | 3.46913 | 0.51878 | 3.11596 |
| R05_negative_ar1_odd_even_gaps | 2.48270 | 0.91756 | 3.66785 | 0.56830 | 3.24752 |
| R06_large_asymmetric_delays | 2.40204 | 0.87244 | 3.50545 | 0.53648 | 3.15730 |
| R07_simultaneous_clock_expiry | 2.35588 | 0.86880 | 3.38423 | 0.53848 | 3.17410 |
| R08_bridged_lead_mixing | 2.44200 | 0.90120 | 3.58337 | 0.55689 | 3.21753 |
| R09_high_diffusion_t_source_fusion | 2.58229 | 0.93580 | 3.76305 | 0.60944 | 3.38140 |
| R10_low_diffusion_t_noise_weight | 2.28864 | 0.84691 | 3.27077 | 0.52845 | 3.10713 |
| R11_anisotropic_burst_suppression | 2.58310 | 0.94094 | 3.81484 | 0.58072 | 3.34938 |
| R12_full_compound_stress | 2.48372 | 0.92352 | 3.69583 | 0.57238 | 3.19039 |

### Unseen controls

The r0_winner replay scored 0.0 on the validation seed with 46/127 checks passing. It exceeded at least one quantitative ceiling in 12 regimes and at least two in 12 regimes.

The strong_competent_baseline replay scored 0.0 on the validation seed with 53/127 checks passing. It exceeded at least one quantitative ceiling in 12 regimes and at least two in 11 regimes.

## Reproduction and boundaries

Build the environment with tag `bmebench-a-bme-181-ieeetbme-eegdm-learning-eeg-repres:r1`. The private gate runs each control or installs solution/solve.sh in a fresh network-disabled container with two CPUs, explicit thread limits, a 3 GiB cgroup, automatic removal and an exit cleanup trap. Use `./gate oracle dev1` or `./gate oracle val1` and `./gate CONTROL dev`. The test script uses a single numerical thread for reproducibility. The retained Role A verifier is under a-verifier. Full receipts and hashes are in results/r1. Pilot files are exploratory and excluded from this table. The public manifest is in PUBLIC-HANDOFF.md. No clinical efficacy or retraining claims are made.
