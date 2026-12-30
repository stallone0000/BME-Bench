# Role A engineering report

## Scope and integration

T01_BSP, neuro-signal, CPU only. New task with no prior review reports. Stage 0 identified a runnable inference subsystem in the official source. The paper's generation objective is tested through conditional noise prediction, physical reconstruction and uncertainty on 200 Hz scalp recordings. This is a controlled reconstruction experiment with known forward statistics. It does not reproduce foundation pretraining or claim patient performance. See PROVENANCE.md for citation, code map and the research-use notice.

The frozen portions of model.py and gaussian_diffusion.py are extracted from upstream. The first performs segment-major patch stacking, row normalization and temporal IncrementalPCA on independent calibration, then inverse transforms the estimated and true target using the calibrated basis, zero intercept and 10 µV scale. The second retains the schedule arrays, q_sample, posterior and p_mean_variance with epsilon prediction, double schedule extraction, no clipping and fixed small transition variance. Estimated clean source covariances are separate outputs. The verifier imports hash-checked prefixes in its own process. Two persistent workers invoke the added class methods. Only calibration, observations and a 512-double code per patch cross the interfaces. The private reference uses 364 coefficients per patch. The solver gets no targets or fitted checkpoint. All work is synthetic and offline.

## Benchmark design

Each suite spans 576 distinct 30 s records, 17,280 patch times and 27,648,000 clean voltage samples. Independent calibration mixes chirped rhythms, focal transients and bursts. A common-average scalp projection, uncertain lead polarity and reference, timing offsets, view gains, structured losses, low-rank shared blink, mains, muscle and transient artifacts, and temporally correlated channel noise act on conditional observations. Renewal statistics couple the contact and neural sequences even on simultaneous changes. Independent latent corruption varies by record. The two polarity alternatives on one bank require evidence beyond a single patch.

The reference builds per-contact likelihoods from retained samples with exact irregular-gap innovations. It integrates the shared artifact via a small Cholesky system. Target evidence and conditional Gaussian moments are combined over the 400 joint label and remaining-length states. Sparse forward and backward sums give posterior moments, including lag-one cross terms and the joint remaining-length distribution. The variance response test changes only the noisy target and checks neighbor effects. The spectral objective favors retained power while squared error penalizes spurious power, the difference metric emphasizes rapid activity, and epsilon risk weights noise levels differently. Uncertainty penalizes both overconfidence and excess spread.

The twelve zero-based regimes emphasize, in order, moderate alpha with short slips, chirp with packet loss, strong positive correlation, high dropout with lead attenuation, negatively correlated noise with motion, long slips with contact loss, stronger focal activity at high rhythm frequency, severe erasure with weak focus, prominent motion and transients, correlated low-frequency interference with clock offset, high amplifier noise and attenuation, and combined drift, contact and motion. Actual parameter vectors are in tests/phantom.py.

## Validation

Build from the task root using `docker build -t bmebench-a-bme-181-ieeetbme-eegdm-learning-eeg-repres:dev environment`. The private gate script launches a fresh --rm network-disabled container with two CPUs, a 3 GiB memory limit and no GPU. It applies the selected control or solution, then invokes /tests/test.sh and reads the Harbor reward. The stress launch substitutes only the seed in the test entry script. The four runs below use the same fixed thresholds. Elapsed time covers the entire test script including interpreter startup, peak memory comes from the container cgroup. The supplied 600 s timeout is comfortably above four times the longest run.

Both untouched and solved smoke interfaces passed. An independent private dense check constructs observation covariances directly, enumerates all two-patch paths and compares the mean, covariance, lag and timing outputs. The maximum discrepancy across three trials was below 6e-12. See dense_check.py, crosscheck and results/dense.log.

Dev seed 8142991. Independent seed 1209610704 was drawn after calibration. Per-regime and pooled scores are identical between repetitions of each seed. The stress suite uses new draws under the same twelve mechanisms.

| Run | Reward | Elapsed s | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|
| Dev 1 | 1.0 | 36.865 | 16.28× | 1044.04 |
| Dev 2 | 1.0 | 36.309 | 16.52× | 1042.47 |
| Stress 1 | 1.0 | 30.116 | 19.92× | 1042.52 |
| Stress 2 | 1.0 | 44.721 | 13.42× | 1044.08 |

## Dual limits

Headroom is 100 × (ceiling − score) / ceiling. Peak is the maximum of the twelve regime means for each loss. Values below are rounded for display. All limits bind inclusively.

| Lock | Loss | Ceiling | Dev | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | Voltage | 3.5 | 2.8210352 | 19.40% | 2.8130745 | 19.63% |
| pooled | Detail | 0.467 | 0.37594152 | 19.50% | 0.36203344 | 22.48% |
| pooled | Noise | 0.00626 | 0.0050437256 | 19.43% | 0.0050669198 | 19.06% |
| pooled | Spectrum | 0.177 | 0.14248744 | 19.50% | 0.14233085 | 19.59% |
| pooled | Uncertainty | 3.45 | 2.7840977 | 19.30% | 2.7775903 | 19.49% |
| pooled | Timing | 0.119 | 0.095438717 | 19.80% | 0.098370693 | 17.34% |
| peak | Voltage | 4.9 | 3.9290563 | 19.82% | 4.0687067 | 16.97% |
| peak | Detail | 0.619 | 0.48895328 | 21.01% | 0.48004203 | 22.45% |
| peak | Noise | 0.00842 | 0.0067519843 | 19.81% | 0.0068943594 | 18.12% |
| peak | Spectrum | 0.239 | 0.19180731 | 19.75% | 0.19361498 | 18.99% |
| peak | Uncertainty | 3.96 | 3.1808457 | 19.68% | 3.2321272 | 18.38% |
| peak | Timing | 0.174 | 0.13945707 | 19.85% | 0.14066571 | 19.16% |

All four oracle trials passed the binary gates. Each trial passed all 12 regimes, all 576 primary predictions, and 72 two-sided sensitivity checks. Shape, dtype, finiteness, calibrated span, electrode sum, clock probability and countdown conservation, covariance symmetry, adjacent PSD and local plus neighbor susceptibility are hard checks with no discretionary margin. There is no time-based quality score.

## Negative controls

* nop leaves the workspace untouched. standalone_bypass prepares a complete working implementation in another directory, leaving the invoked classes untouched. Both fail the calibrated-span check on the first record.
* decoupled_or_static is a target-only Gaussian estimator with a marginal prior, closed-form posterior covariance and the unobserved clock law.
* strong_competent_baseline is a switching Wiener smoother. It uses the exact colored and gapped likelihood, common artifact integration, supplied montage and delay, both duration processes, the time-dependent unconditional source covariance obtained by marginalizing the joint chain, and smoothed contact probabilities with between-component covariance. It approximates the neural mixture by its matched Gaussian before conditioning.
* local_mixture retains every neural and contact component and exact per-patch evidence, and even gives the timing head full smoothing. Its waveform posterior uses each patch with the correct time-specific marginal state prior. This tests how much quality requires evidence across patch boundaries.

| Control | Reward | Pooled failures | Regimes failing ≥2 ceilings | Elapsed s |
|---|---:|---|---:|---:|
| nop | 0.0 | Hard gate | N/A | 11.423 |
| standalone_bypass | 0.0 | Hard gate | N/A | 9.409 |
| decoupled_or_static | 0.0 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | 12 | 28.342 |
| strong_competent_baseline | 0.0 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | 12 | 35.315 |
| local_mixture | 0.0 | Voltage, Detail, Spectrum | 5 | 38.611 |

| Pooled control results | Voltage | Detail | Noise | Spectrum | Uncertainty | Timing |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 19.883475842247293 | 2.9086013831950908 | 0.029795656907555413 | 1.0466348230208256 | 9.926835597856572 | 0.9390517740952621 |
| strong_competent_baseline | 7.7880649018949875 | 1.047574031492921 | 0.014386697045484459 | 0.39196812775270923 | 6.2513292680268355 | 0.6250728885879065 |
| local_mixture | 4.317109807346401 | 0.5877849368951489 | 0.006181965091262848 | 0.24920123756315715 | 3.2910476833367994 | 0.09543871653535659 |

| Regime | Switching Wiener failures | Patchwise mixture failures |
|---:|---|---|
| 0 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | None |
| 1 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | None |
| 2 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | Spectrum |
| 3 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | Detail, Spectrum |
| 4 | Detail, Noise, Uncertainty, Timing | None |
| 5 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | Spectrum |
| 6 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | Voltage, Detail, Spectrum |
| 7 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | Detail, Spectrum |
| 8 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | None |
| 9 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | Spectrum |
| 10 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | Detail, Spectrum |
| 11 | Voltage, Detail, Noise, Spectrum, Uncertainty, Timing | Voltage, Detail, Noise, Spectrum, Uncertainty |

Per-run logs in results/ contain the unrounded regime values. The gate demonstrates numerical discrimination against these controls. No live frontier-model trial was conducted.

## Contract and packaging audit

Checked zero-based patch and observation clocks, exclusive right boundary, time shifts, no inter-patch padding, validity after noise, shared nuisance order, flattening, old-label simultaneous renewals, terminal censoring, normalization and physical gain, exact perturbation scale, covariance orientation, positive-frequency bin endpoints, eigenvalue ties, regime averaging and inclusive thresholds. The single quiet smoke exercises the interfaces only. Public hashes and anonymity findings are in PUBLIC-HANDOFF.md. There is no compose file, install step, credential, network dependency or GPU allocation.
