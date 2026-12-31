# Role A verification, Round 1

The reference passed all 17 cases twice on each seed set. Across both pooled and worst-regime limits the observed margins ranged from 15.08% to 20.89%. The smallest margin was validation airflow. The runs cover 6,341 development and 6,394 validation airflow comparisons, with no reversals. The exact winner, the rate-compliant winner and the joint baseline each exceeded one or more quality limits in every regime.

## Scope

This revision keeps the signal reconstruction task and the original encoder entry point. The paper and release crosswalk in PROVENANCE.md still applies. I checked the local release at babb9652db490cdc2d6416e9dd84cb752776398b. The syntax trees of both decoder forward methods, both encoder building blocks, the mask routine without its decorator, loss_recon_val and sim_loss agree with the checkout. See round1/ground.py and upstream.log. The installed mask generator is used by smoke. The private generator implements the complementary sampling law with minimum coverage and a skewed switching case. The verifier calls the shared encoder, decodes, masks and fuses on the original 100 Hz clock. It scores the installed channel loss, the bankwise cosine and MSE loss and all 90 within-epoch contrastive hinges. The private parity test ran with the starter in the nop container.

The original paper motivates these signals, masked views and losses. The front end, fixed decoder, transmission constraints and synthetic cohorts are benchmark extensions. No patient data, pretrained weights, diagnostic labels or clinical performance claims are involved. The verifier runs in process and checks frozen files, encoder dispatch and relevant function identities. As in the contract it assumes compliant local code, and is not a security sandbox.

## Structural changes

The old solution could regress each bank against its own monitor, then combine the two recovered traces. Now each bank has two different monitor paths. A third electrical source reaches every active input but is absent from both monitors. The source has a drifting envelope, random short surges and colored power overlapping respiration, cortical rhythms or muscle. Switching changes its signed coupling. It competes with genuine shared EEG and ocular activity. The two noise mechanisms follow different gain laws. No disturbance labels or quiet intervals are supplied.

Each epoch has 12,000 visible decoder positions. The transmitter allows 5,000 nonzero words per epoch and 570 per simultaneous patch pair, shared across both banks. Any invisible coefficients consume capacity too. Masking does not hide rate violations. The scorer records all five losses even for an over-budget answer. The full epoch remains available offline. There is no causal claim.

The three lead-group errors compete for the same capacity. Quiet bank segments can lose cosine agreement when words concentrate on high-power bursts. Cross-patch energy shifts can move triplet hinges even at small waveform error. The strict ordering check rejects a single reversal or tie for an attenuated versus recovered breath. Both score ceilings use raw floating-point values. The resource checks include the harness.

## Private reference

The reference jointly fits the monitored paths and gain using channel-dependent spectral weighting and banded curvature regularization. Cross-spectra of simultaneously acquired leads initialize the ten signed return couplings. Alternating fits separate patch-specific return power from changes in the visible lead set, then refine the common waveform using estimated physiological uncertainty. The next monitored fit sees the updated residual. Whole-epoch filtering and energy normalization precede patch projection. Weighted coefficient selection enforces both payload bounds, reserving additional priority for flow detail. No generator parameters, labels, files or seeds enter the reference.

## Replay and discrimination

The original job retained commands and verifier outputs. The exact installed edits were reconstructed in a-controls/r0_winner from the transcript. The replay instructions are there. The archived tests gave 1.0 with all 17 cases passing, including 7,308 qualifying pairs and no reversals. The replay matched every regime's numerical scores, pooled scores, maxima and pair counts from the job exactly. round1/check.py verifies equality. The archived task is untouched.

Each row below ran through the same final Docker verifier on the default seeds. Quality failures count regimes exceeding at least one continuous limit, independent of rate and airflow. Rate failures count regimes with at least one packet or epoch overrun. The five scores are pooled. All these controls passed the integrity, tensor, replay and memory checks.

| Control | Reward | Quality failures /12 | Rate failures /12 | neural | chin | flow | shape | contrast | Reversals | Wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r0_winner | 0.0 | 12 | 12 | 0.2619304 | 0.2586306 | 0.0754631 | 1.1545141 | 0.5178605 | 6 | 147.19 |
| winner_budget | 0.0 | 12 | 0 | 0.2597112 | 0.2572515 | 0.0753112 | 1.1560602 | 0.5184987 | 6 | 159.55 |
| strong_competent_baseline | 0.0 | 12 | 0 | 0.0187240 | 0.0153216 | 0.0037487 | 0.0837715 | 0.1076693 | 0 | 54.04 |
| sequential_pca | 0.0 | 3 | 0 | 0.0127664 | 0.0112484 | 0.0033266 | 0.0582693 | 0.0582895 | 0 | 34.31 |
| decoupled_or_static | 0.0 | 12 | 0 | 0.1934082 | 0.2966009 | 0.0534647 | 0.9710564 | 0.4408850 | 4 | 19.34 |
| standalone_bypass | 0.0 | 12 | 12 | 2.3554441 | 2.3350739 | 2.3264834 | 4.2460512 | 1.8835766 | 1186 | 12.55 |
| nop | 0.0 | 12 | 12 | 2.3554441 | 2.3350739 | 2.3264834 | 4.2460512 | 1.8835766 | 1186 | 10.57 |
| dense | 0.0 | 0 | 12 | 0.0069034 | 0.0055262 | 0.0020920 | 0.0307062 | 0.0486761 | 0 | 43.67 |


* r0_winner installs the recovered submission unchanged. winner_budget retains its waveform estimator and transmits the largest feasible coefficients by magnitude. This isolates its signal errors from rate rejection.
* strong_competent_baseline is the first working joint Round 1 pilot. It fits both monitor paths, signed bank scalars and varying contact, estimates ten return loadings from simultaneous cross-spectra, alternates cancellation, denoises and obeys both packet limits. It treats return variance as stationary when pooling across switches. The private source is stationary.inc.
* sequential_pca fits the full two-monitor model, then estimates the common mode locally using the principal direction in each patch's upper band, with frequency-weighted projection and the reference packer.
* decoupled_or_static uses separate spectrally weighted 24-tap fits on each lead with both monitors and the same packer. standalone_bypass runs a standalone least-squares and Wiener filter and writes a real waveform file. The verifier ignores that file. nop retains the starter projection. dense runs the reference before word selection to isolate the physical gate.

## Calibration and unseen validation

The private generator extends the twelve acquisition and clinical profiles of the previous independent verifier. The 96-epoch pilots compared a stationary variance fit, patch variance correction and in-band refinement. The 240-epoch calibration used the development seeds and offsets 4201973 and 9187301. Preliminary logs against provisional limits are not gate trials. The two ceilings were centered near 19.5% margin.

The 240-epoch stress study is preserved under round1/stress240. The original serial oracle earned 1.0 on both development and held-out offset 206022622. Concurrent runs on the shared host increased repeat times to 203.557 and 186.947 seconds. I switched to two CPU workers sharing the container limits. Numerical results matched exactly for both cohorts. Under contention, those large batches still took 200.681 and 183.028 seconds. The recovered winner and its packet-limited variant both missed quality limits in all 12 regimes on that larger study. The unchanged oracle and quality limits were retained for the final 120-epoch workload, 1,440 independently synthesized epochs per run. That change trades some statistical precision for verification speed under load. All controls were rerun at the final size. The private serial ablations use the original estimator saved in a-controls/single.inc. The final workers execute NumPy and SciPy only, in acquisition order on return. VmHWM is the main process peak. Docker limits the entire container to 4 GiB.

The final source manifest is round1/freeze.sha256. After freezing the task, a new seed offset of 368799949 was drawn for all twelve validation regimes. The runner copies the tests and changes only the seed literals, including the probe data. Repeat runs use clean containers. The combined gate compares every regime's numerical scores and counts exactly, excluding timing and memory. Headroom is 100 times one minus score divided by limit, applied separately to pooled scores and the maximum over regimes. Easier individual regimes can have more room under the shared worst-case limit.

| Run | Reward | Cases | Reversals / pairs | Max patch | Max epoch | Peak MiB | Wall s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 1.0 | 17 | 0 / 6341 | 570 | 5000 | 782.31 | 52.674 |
| repeat | 1.0 | 17 | 0 / 6341 | 570 | 5000 | 786.88 | 43.338 |
| validation | 1.0 | 17 | 0 / 6394 | 570 | 5000 | 786.48 | 71.361 |
| validation_repeat | 1.0 | 17 | 0 / 6394 | 570 | 5000 | 784.33 | 29.124 |

Longest reference verifier wall time was 71.361 s. The inner process deadline allowed 7.99× that duration and the task deadline allowed 8.41×.

| Scope | Metric | Limit | Dev | Dev margin | Validation | Validation margin |
| --- | --- | --- | --- | --- | --- | --- |
| pooled | neural | 0.0115 | 0.00923458 | 19.70% | 0.00931582 | 18.99% |
| pooled | chin | 0.0118 | 0.00938023 | 20.51% | 0.00948994 | 19.58% |
| pooled | flow | 0.00271 | 0.00219360 | 19.06% | 0.00219142 | 19.14% |
| pooled | shape | 0.0535 | 0.04311231 | 19.42% | 0.04387258 | 18.00% |
| pooled | contrast | 0.0618 | 0.04943847 | 20.00% | 0.05143838 | 16.77% |
| max_regime | neural | 0.0148 | 0.01170913 | 20.88% | 0.01191012 | 19.53% |
| max_regime | chin | 0.0148 | 0.01170853 | 20.89% | 0.01202284 | 18.76% |
| max_regime | flow | 0.00497 | 0.00396612 | 20.20% | 0.00422048 | 15.08% |
| max_regime | shape | 0.0664 | 0.05301517 | 20.16% | 0.05496746 | 17.22% |
| max_regime | contrast | 0.089 | 0.07466036 | 16.11% | 0.07283197 | 18.17% |

### Development regime details

| Regime | neural | chin | flow | shape | contrast | Pairs |
| --- | --- | --- | --- | --- | --- | --- |
| R01 multistate_smooth_drift | 0.0078356 | 0.0080188 | 0.0019785 | 0.0365479 | 0.0470941 | 353 |
| R02 high_pickup_asymmetric_banks | 0.0091878 | 0.0088066 | 0.0021834 | 0.0416808 | 0.0482884 | 428 |
| R03 rapid_contact_steps | 0.0085919 | 0.0085188 | 0.0019517 | 0.0397078 | 0.0479059 | 498 |
| R04 fast_drift_08hz_surge | 0.0106585 | 0.0090837 | 0.0027717 | 0.0493568 | 0.0504993 | 402 |
| R05 colored_inband_neural_overlap | 0.0087192 | 0.0079741 | 0.0022900 | 0.0386696 | 0.0473935 | 238 |
| R06 inband_chin_and_tones | 0.0079974 | 0.0098235 | 0.0014816 | 0.0403753 | 0.0465258 | 479 |
| R07 negative_lag_multilobe_fir | 0.0085778 | 0.0088929 | 0.0019041 | 0.0385283 | 0.0437203 | 376 |
| R08 ringing_fir_pulsatile_transients | 0.0076869 | 0.0095192 | 0.0016178 | 0.0367926 | 0.0403899 | 437 |
| R09 apnea_hypopnea_lowfreq_pickup | 0.0107426 | 0.0090445 | 0.0039661 | 0.0530152 | 0.0746604 | 1251 |
| R10 arousal_bursts_boundary_crossing | 0.0102608 | 0.0106591 | 0.0023110 | 0.0473935 | 0.0509417 | 769 |
| R11 high_sensor_noise_ceiling | 0.0117091 | 0.0117085 | 0.0023560 | 0.0525851 | 0.0517327 | 518 |
| R12 skewed_switching_correlated_witness | 0.0088475 | 0.0105129 | 0.0015115 | 0.0426948 | 0.0441097 | 592 |

### Validation regime details

| Regime | neural | chin | flow | shape | contrast | Pairs |
| --- | --- | --- | --- | --- | --- | --- |
| R01 multistate_smooth_drift | 0.0077507 | 0.0075897 | 0.0018700 | 0.0358114 | 0.0483459 | 453 |
| R02 high_pickup_asymmetric_banks | 0.0090474 | 0.0089354 | 0.0021107 | 0.0419789 | 0.0534516 | 386 |
| R03 rapid_contact_steps | 0.0089806 | 0.0092249 | 0.0019011 | 0.0413217 | 0.0532167 | 540 |
| R04 fast_drift_08hz_surge | 0.0105281 | 0.0084259 | 0.0026769 | 0.0495091 | 0.0540887 | 378 |
| R05 colored_inband_neural_overlap | 0.0090077 | 0.0084804 | 0.0021868 | 0.0399277 | 0.0459881 | 304 |
| R06 inband_chin_and_tones | 0.0083235 | 0.0101710 | 0.0013552 | 0.0416562 | 0.0417086 | 292 |
| R07 negative_lag_multilobe_fir | 0.0088012 | 0.0091679 | 0.0021450 | 0.0403281 | 0.0470664 | 343 |
| R08 ringing_fir_pulsatile_transients | 0.0077784 | 0.0096524 | 0.0016875 | 0.0384651 | 0.0406532 | 414 |
| R09 apnea_hypopnea_lowfreq_pickup | 0.0104276 | 0.0087501 | 0.0042205 | 0.0512146 | 0.0728320 | 1218 |
| R10 arousal_bursts_boundary_crossing | 0.0100209 | 0.0106881 | 0.0022145 | 0.0461243 | 0.0544116 | 784 |
| R11 high_sensor_noise_ceiling | 0.0119101 | 0.0120228 | 0.0023104 | 0.0549675 | 0.0573783 | 518 |
| R12 skewed_switching_correlated_witness | 0.0092136 | 0.0107707 | 0.0016184 | 0.0451664 | 0.0481195 | 764 |

## Reproduction and handoff

From the task root build the environment with `docker build -t bmebench-a-bme-319-ieeetnsre-psg-mae-robust-multitask:r1 environment`. From the private authoring directory run `round1/run dev oracle`, `round1/run repeat oracle`, `round1/run validation oracle $(cat round1/validation_offset)` and the same command with validation_repeat. For each control use `round1/run NAME NAME`. The archived test command is `round1/run original r0_winner`. The runner uses disposable, network-disabled ARM64 containers, two CPUs and four numerical thread caps of two. Each run has time.log and verifier/{results.json,reward.txt}. Run `python3 -B round1/check.py` for the combined gate. Remove the task tag after verification. The historical B and C reports concern Round 0. Role B should independently verify Round 1, including the common source, the dual word count and the two quality locks. Public files are covered by PUBLIC-HANDOFF.md. Only the single-epoch interface smoke is public.
