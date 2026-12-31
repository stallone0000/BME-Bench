# Role A engineering report

## Scope

The paper's stimulus branch is runnable on ARM64. We retain its electrophysiology operators and ask for a new inverse front end under overlapping responses. This is a controlled synthetic assessment of neural signal processing, with no patient data, clinical claims, model training race or unpublished pretrained assets. The solution does not reproduce the paper’s entire 15-model comparison. See PROVENANCE.md for the chosen branch and differences.

## Execution and coupling

* Per suite, 12 regimes × 6 independent subject blocks × 144 recorded pairs give 20,736 single-event fields. Each block has 448 independent clean library examples and 144 independent background records. Observations are average-referenced eight-lead, 200 Hz waveforms with known event markers. The paired events share recording conditions, and the second overlaps the first. Neither labels nor clean responses for the pairs enter the worker.
* Five evoked projections carry a sensory complex, later negative response and competing central and parietal positivities. The simulator varies width, gain, correlated fast/slow latencies, within-session timing drift, scalp topographies, response suppression and slow changes in gain. Disturbances include colored spatial sources, narrow alpha, nonstationary ocular deflections and muscle bursts. In verifier order the profiles emphasize moderate overlap, very close pairs, low alpha with drift, ocular contamination, slow background, latency drift with high jitter, weak late response, muscle bursts, weak contrast at long separation, gain versus contrast mismatch, severe timing spread with blinks, and simultaneous short separation, drift and artifact. These are stress regimes, not clinical cohorts.
* The two editable suffixes live in the upstream layer and model. The fixed Model.forward paired path requires separate(), then the upstream normalize_batch_ts and supervised() encoder/flattening path with identity projection, then readout(). The original 91-channel-descriptor operator runs in both the model and an independent scoring process. The marker prefixes and normalizer are verified by SHA-256. The grader copies just the sanctioned modules into fresh packages. A second copy of only the verified scorer code measures the recovered waveforms. Float buffers have fixed sizes and no executable serialization. A separate program cannot replace the required hooks. This is a functional interface boundary, not a security sandbox against malicious root code.
* The reference aligns the lead field on the block average, estimates a frequency-dependent noise metric in the average-reference subspace, partitions each class by waveform variation and builds local covariance factors. Both shifted response dictionaries share one likelihood. It integrates out paired random effects with Cholesky solves, fits a spatial correction on the reconstructed overlap and repeats inference. The waveform and class summaries use different posterior temperatures. A regularized morphological readout on the actual 91 features contributes a second probability estimate. This balances restoration of sharp extrema with shrinkage, timing and confidence under ambiguous overlap. The estimator receives no generator parameters, seed or identity of a hidden regime.
* A first exploratory version allowed direct empirical matching. We extended the phantom with subject topography shift, position-dependent gain and within-session modulation. The final atlas control also estimates a ridge spatial correction and the two response gains. All controls and scores below use the final task.

## Acceptance

All six lower-is-better errors are averaged within each regime and pooled equally. Each also has a worst-regime ceiling. Headroom is the unused fraction of the published error budget, 100 × (limit − error) / limit. The physical gates require every output to be finite, bounded and correctly shaped, with absolute field ≤35 µV, pre-onset magnitude and absolute spatial mean ≤1e−7 µV and probabilities in [0,1]. A single violation fails. The same applies to missing hooks, a broken fixed path or execution failure.

## ARM64 evidence

Harbor 0.28.0 parsed the task. We built the authorized development tag and ran disposable Docker containers with networking off, 2 CPUs, the four required two-thread environment limits and a 3 GiB cgroup. Small numerical operations use single-thread pools to avoid contention. This branch uses PyTorch CPU and SciPy with no GPU, checkpoint, package install or network access. We therefore used gpus = 0 and omitted the GPU Compose override. The only public fixture checks the interface. The reference passed that fixture.

Early concurrent eight-block pilots under heavy host contention took up to 154.36 s. Final suites use six blocks per regime, a smaller library, compressed clustering inputs and tighter thread control. Seed 355 is the development suite. An initial check on 690824 passed but suggested more room was needed on two worst-regime gates. Field and probability ceilings moved from 0.306 and 0.288 to 0.313 and 0.301. Seed 20261231 was withheld until after locking those limits. The stress runs use a temporary copy of the verifier with only the seed changed. The private eval and run scripts describe the invocation. Full results are in formal/. Runtime is a resource check, never a quantitative metric.

| Suite | Rewards | Seconds | Min timeout factor | Peak cgroup MiB | Scores identical |
|---|---|---|---:|---:|---|
| dev | 1.0, 1.0 | 45.9, 40.25 | 13.07× | 798.77 | yes |
| 20261231 | 1.0, 1.0 | 42.38, 34.7 | 14.16× | 803.09 | yes |
| 690824 | 1.0, 1.0 | 32.04, 28.64 | 18.73× | 801.42 | yes |

Each cell gives error and remaining budget. All six runs passed all physical and discrete gates on all 72 blocks. Invalid fields, invalid probabilities and skipped blocks each have budget zero and observed count zero.

| Axis | Gate | Limit | Dev | Independent | Calibration repeat |
|---|---|---:|---:|---:|---:|
| Field | pool | 0.279  | 0.228045 (18.26%) | 0.226849 (18.69%) | 0.229529 (17.73%) |
| Interval | pool | 0.273  | 0.221288 (18.94%) | 0.218998 (19.78%) | 0.219783 (19.49%) |
| Timing (ms) | pool | 42.1  | 34.448091 (18.18%) | 33.420153 (20.62%) | 33.041781 (21.52%) |
| Spectrum and dynamics | pool | 0.164  | 0.133525 (18.58%) | 0.133480 (18.61%) | 0.134735 (17.84%) |
| Probability | pool | 0.254  | 0.208804 (17.79%) | 0.195962 (22.85%) | 0.205795 (18.98%) |
| Condition contrast | pool | 0.225  | 0.184165 (18.15%) | 0.173712 (22.79%) | 0.176779 (21.43%) |
| Field | worst | 0.313  | 0.246927 (21.11%) | 0.251650 (19.60%) | 0.262085 (16.27%) |
| Interval | worst | 0.292  | 0.234671 (19.63%) | 0.244716 (16.19%) | 0.238287 (18.39%) |
| Timing (ms) | worst | 49.6  | 40.069625 (19.21%) | 41.361038 (16.61%) | 41.793619 (15.74%) |
| Spectrum and dynamics | worst | 0.183  | 0.147969 (19.14%) | 0.150910 (17.54%) | 0.147203 (19.56%) |
| Probability | worst | 0.301  | 0.234209 (22.19%) | 0.224108 (25.55%) | 0.252386 (16.15%) |
| Condition contrast | worst | 0.264  | 0.212441 (19.53%) | 0.197366 (25.24%) | 0.220382 (16.52%) |

Binding headroom for dev in axis order is 18.26%, 18.94%, 18.18%, 18.58%, 17.79%, 18.15%.

Binding headroom for 20261231 in axis order is 18.69%, 16.19%, 16.61%, 17.54%, 22.85%, 22.79%.

Binding headroom for 690824 in axis order is 16.27%, 18.39%, 15.74%, 17.84%, 16.15%, 16.52%.

For each axis both tests must pass. The binding margin is the smaller of the pooled and worst-regime margins. All six pooled gates and four of six worst-regime gates fall within 15–24% on the independent run. Two secondary worst-regime margins on that run reach 25.55% (probability) and 25.24% (contrast). The corresponding pooled margins are 22.85% and 22.79%. I kept the ceilings frozen for this blind check. Both secondary margins are below 28%.

## Mechanical controls

In the following tables the error order is field, interval, timing in ms, spectrum and dynamics, probability, condition contrast. A regime is counted once even when several ceilings fail.

| Control | Reward | Failed pooled axes | Regimes losing ≥1 / ≥2 | Pooled errors or failure |
|---|---:|---:|---:|---|
| nop | 0.0 | n/a | n/a | Unimplemented recovery in Model.forward |
| standalone_bypass | 0.0 | n/a | n/a | Unimplemented recovery in Model.forward |
| decoupled_or_static | 0.0 | 6/6 | 12 / 12 | 0.67586 / 0.60591 / 81.44623 / 0.33552 / 0.53659 / 0.72149 |
| atlas_search | 0.0 | 2/6 | 9 / 1 | 0.29956 / 0.24867 / 34.31321 / 0.16221 / 0.23947 / 0.28177 |
| strong_competent_baseline | 0.0 | 5/6 | 12 / 8 | 0.28620 / 0.31074 / 45.05312 / 0.17210 / 0.22474 / 0.26482 |

The bypass writes a separate paired-window predictor and leaves the model unchanged. Static uses independent matched templates with a rest variance estimate and probability-weighted reconstruction. The search control uses a grand-average spatial fit, frequency-dependent spatial whitening, position-specific gain estimates and joint posterior summation over all 448² library pairs per observation. The strong control uses the same adaptive mapping and noise treatment, two rank-45 class-specific covariance models and all four joint label hypotheses. It integrates Gaussian random effects in the overlapping sensor measurements and returns paired conditional waveform estimates and posterior probabilities. Unlike a stationary single Gaussian per class, the reference can represent multiple latency modes. It also refines the participant mapping after separation. No control is handicapped by invalid numerical output or a smaller time budget. No live frontier-agent solve was attempted.

| Regime (1-based) | Strong errors | Failed axes |
|---|---|---|
| 1 | 0.27899 / 0.31501 / 39.82603 / 0.15837 / 0.21757 / 0.30870 | Interval, Condition contrast |
| 2 | 0.29599 / 0.32578 / 48.40603 / 0.17952 / 0.22673 / 0.26389 | Interval |
| 3 | 0.27939 / 0.29897 / 50.09024 / 0.15970 / 0.25340 / 0.27547 | Interval, Timing (ms), Condition contrast |
| 4 | 0.27703 / 0.30054 / 37.78700 / 0.15735 / 0.19938 / 0.31354 | Interval, Condition contrast |
| 5 | 0.28547 / 0.29184 / 52.88375 / 0.17976 / 0.22891 / 0.21869 | Timing (ms) |
| 6 | 0.27560 / 0.31368 / 37.56330 / 0.18821 / 0.18592 / 0.21546 | Interval, Spectrum and dynamics |
| 7 | 0.29535 / 0.33571 / 38.66337 / 0.17404 / 0.22175 / 0.24182 | Interval |
| 8 | 0.29022 / 0.34149 / 45.00977 / 0.17049 / 0.22751 / 0.29043 | Interval, Condition contrast |
| 9 | 0.25966 / 0.29008 / 48.62359 / 0.15194 / 0.23375 / 0.27002 | Condition contrast |
| 10 | 0.28585 / 0.29956 / 42.78628 / 0.16967 / 0.24287 / 0.26770 | Interval, Condition contrast |
| 11 | 0.29354 / 0.29837 / 51.32053 / 0.18062 / 0.21047 / 0.23623 | Interval, Timing (ms) |
| 12 | 0.31729 / 0.31780 / 47.67759 / 0.19552 / 0.24864 / 0.27585 | Field, Interval, Spectrum and dynamics, Condition contrast |

The status count uses the stricter two-axis criterion (8 of 12), versus 12 of 12 failing one or more.
