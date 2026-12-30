# Role A repair verification

## Frame alignment repair

Only environment/CONTRACT.md changed in the task. Both phase increments end at their indexed frame, including frame zero. The updated contract defines both recurrences in cycles, the same-frame respiratory modulation and the exact first and last rate indices in each average. This resolves the one-frame ambiguity in B-REPORT.md. No labels, thresholds, solver or verifier code changed in this repair.

In the rebuilt ARM64 image, check-phase.py compared successive phase differences against ending-frame rates and independently calculated both mean rates from phase endpoints at all 1,260 centers. Both checks passed within 1e-9 per minute. The public smoke passed in the same container. See runs/phase-check.log. The oracle1, oracle2 and four control rows below are fresh Docker runs. The frozen runs and Harbor results document the previous calibration.

## Cycle tracking and upstream execution

The previous solver joined the optical samples across tracking outages with straight lines. A gap spanning a heartbeat could erase a crest and shift a six-second rate by 10 bpm. The repaired solver excludes low-precision frames from demodulation and harmonic regression. A continuously integrated spectral ridge carries phase through the gap. A shared three-harmonic pulse shape and local quadratic corrections jointly estimate amplitude and phase using reliable samples on both sides. Peak interpolation and all measurement heads are unchanged. No label, record identity or outage schedule enters either stage.

The solution installs both methods in the cleaned source. Each packet runs through camera.run, the pinned MLoraLinear projection, three gated rank-one experts, robust chromatic regression with affine nuisance fields, and the coupled vital-sign heads. Respiratory estimation combines beat-clock and amplitude modulation. Oxygen estimates use calibrated red/blue pulsatility. The worker verifies nine distinct calls, including the measurement head. The judge checks the frozen source prefixes and computes the standardized P_loss3 formula independently. The simulation covers 60 one-minute optical records and 1,260 centers. This tests phantom inference only.

## Direct Docker replay

The public smoke passed. The four original failures now have matching crest counts. See runs/replay.log.

| Record | Center | Clean / recovered | Target bpm | Estimate bpm | Record max error |
|---|---:|---:|---:|---:|---:|
| ramp/0 | 1500 | 89 / 89 | 72.549396 | 72.521790 | 0.094238 |
| slow_breath/1 | 840 | 82 / 82 | 73.924602 | 73.906236 | 0.076020 |
| illumination/3 | 720 | 76 / 76 | 72.252977 | 72.243795 | 0.092578 |
| illumination/4 | 540 | 80 / 80 | 75.524476 | 75.474768 | 0.144256 |

## Verification and calibration

During the previous repair, the original B suite was preserved under runs/frozen/tests with digests in b-controls/frozen.sha256. The final solver passed it twice before recalibration. Its large margins and the strong control’s single failed center required tightening. Only the three numerical limit vectors and their published table changed. The generator, seeds, labels, worker, formulas, check count and resource limits are identical. All per-record scores agree exactly across both pairs of clean Docker runs.

Native Harbor 0.28.0 evidence is under synth/a-repair-jobs in directories with the following suffixes.

| Suffix | Pass | Reward | Exceptions | Verifier seconds | Timeout multiple | Sampled RSS bytes |
|---|---:|---:|---:|---:|---:|---:|
| final-frozen | 77/77 | 1.0 | 0 | 7.790 | 77.0× | 851193856 |
| calibrated | 77/77 | 1.0 | 0 | 6.861 | 87.5× | 771452928 |

## Continuous limits

Margin equals 100 × (limit − error) / limit. Each regime and center row uses the largest observed error across its scope. The same errors passed the original limits.

| Scope | Metric | Original limit | Final limit | Error | Final margin |
|---|---|---:|---:|---:|---:|
| Pool | Waveform | 0.00705 | 0.00076 | 0.000614404 | 19.16% |
| Pool | Optical | 0.1265 | 0.047 | 0.037764430 | 19.65% |
| Pool | Crest ms | 5.84 | 1.48 | 1.188393714 | 19.70% |
| Pool | HR bpm | 0.109 | 0.042 | 0.033911823 | 19.26% |
| Pool | RR breaths/min | 0.292 | 0.085 | 0.068218869 | 19.74% |
| Pool | Sat points | 0.78 | 0.47 | 0.378299708 | 19.51% |
| Worst regime | Waveform | 0.0152 | 0.00128 | 0.001037008 | 18.98% |
| Worst regime | Optical | 0.192 | 0.058 | 0.047929871 | 17.36% |
| Worst regime | Crest ms | 9.3 | 2.6 | 2.081679341 | 19.94% |
| Worst regime | HR bpm | 0.166 | 0.057 | 0.045935795 | 19.41% |
| Worst regime | RR breaths/min | 0.454 | 0.095 | 0.076007280 | 19.99% |
| Worst regime | Sat points | 1.16 | 0.7 | 0.562339907 | 19.67% |
| Worst center | HR bpm | 0.76 | 0.26 | 0.208606157 | 19.77% |
| Worst center | RR breaths/min | 3.84 | 0.58 | 0.464350722 | 19.94% |
| Worst center | Sat points | 3.92 | 2.16 | 1.737920094 | 19.54% |

## Docker gate

Each clean run uses two CPUs, no network, a 3 GiB cgroup and no GPU. The 77 checks include 60 records with all center caps, 12 regime checks, the pool, source integrity, exact repeatability, worker exit and memory. Invalid executions stop early. The hard type, shape, finite-value, spacing and physiological bounds pass on every oracle record. Binary checks have no percentage margin.

| Variant | Passed | Failed | Reward | Seconds | Peak cgroup bytes |
|---|---:|---:|---:|---:|---:|
| oraclefreeze1 | 77 | 0 | 1.0 | 7.568 | 465166336 |
| oraclefreeze2 | 77 | 0 | 1.0 | 7.058 | 463097856 |
| oracle1 | 77 | 0 | 1.0 | 9.108 | 465170432 |
| oracle2 | 77 | 0 | 1.0 | 12.496 | 466071552 |
| nop | 2 | 1 | 0.0 | 2.021 | 430452736 |
| standalone_bypass | 2 | 1 | 0.0 | 2.495 | 430485504 |
| decoupled_or_static | 4 | 73 | 0.0 | 7.872 | 454860800 |
| strong_competent_baseline | 70 | 7 | 0.0 | 12.036 | 461737984 |

The untouched workspace and the independent estimate module leave the required reconstruction missing. Static reconstruction applies separate per-color affine rejection and fixed bandpass filtering. The strong implementation uses whitened contrasts, seven robust joint spatial fits, confidence-weighted color fusion, adaptive filtering, interpolated crests, a cubic clock and combined modulation spectra. Its failed regime means follow. Per-record maxima and exact unrounded results are in runs/strong_competent_baseline.log.

| Regime | Exceeded limits with observed values |
|---|---|
| ramp | Waveform 0.00159211, Optical 0.05861515 |
| slow_breath | RR breaths/min 0.11324502 |
| read_noise | Waveform 0.00228807, Optical 0.06923859, Crest ms 2.82918991, HR bpm 0.06421681 |
| tracking | Waveform 0.00292561, Optical 0.07393756, RR breaths/min 0.19995930 |
| compound | Waveform 0.00159811, Optical 0.06048245 |
