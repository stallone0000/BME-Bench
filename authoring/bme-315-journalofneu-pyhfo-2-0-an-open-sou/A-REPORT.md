# Role A repair and verification

## Finding and changes

The extracted NumPy spectrum helper used math.floor without importing math. The import now lives in the locked module prefix. The one public smoke fixture calls the helper on its existing clip and checks shape and finiteness. Both the starter and installed reference gave elementwise identical spectra to the pinned upstream NumPy branch for 511, 512 and 513 samples, including the default 512 bins. A modified prefix failed the integration check. See `repair/check_spectrum.py` and `repair/final-spectrum.log`.

The verifier change is limited to the starter SHA-256, prefix length (1686 bytes) and prefix SHA-256 for utils_feature.py. The acquisition, test logic, independently generated Role B fixtures, contract, scoring and ceilings are unchanged. PUBLIC-HANDOFF.md covers all ten public files. The complete 17-file task tree passed the anonymity scan. The earlier independent B and C receipts refer to the prior task. The new Harbor runs below are author-side verification for Role B review.

## Signal processing

The paper and commit mapping are in PROVENANCE.md. The 2 kHz depth-contact front end applies the upstream two-pass Chebyshev II filter along time after 128-sample reflection. The original detector's robust RMS, merging, duration and peak checks determine admission and alignment. The longest eligible interval wins, then midpoint proximity and then earliest rounded-up midpoint. Contact 0 sample 256 marks this midpoint. The offline solver receives synchronized 512-sample raw and filtered clips. All genuine packets contribute to conditional metrics, even on a negative call. Recovery includes signed tails beyond the half-open two-standard-deviation interval. This research phantom supports no patient-care inference.

The detector extension fits a chirped Gaussian in a multichannel analytic signal after flank interference subtraction. It estimates complex spatial gains, compares causal ringing, removes the focal waveform and matches whitened spike templates. The review extension combines these observations and returns probabilities, bounds and the reconstructed signal. The untouched and standalone controls cannot satisfy the required in-place extensions.

## Calibration and repeatability

Both original oracle runs passed the development suite and seed 1120930608. That first challenge exposed margins below 15% for stress artifacts, standard boundary and source errors, and balanced calls. It became a calibration case. To stabilize uncertain durations the reference now shrinks width toward 26 samples before projecting the waveform and uses the original fit for the short-event penalty. It also scores joint deviations from a reversed adjacent contact and weak distant pickup. The solver never receives a regime or seed. We froze the reference before running the next holdout, using the first 32 bits of the locked prefix hash for its seed.

The private Role A suite uses 12 regimes of 1920 attempted clips each. The generators and scoring match the archived suite, with updated byte locks. Run `./run NAME oracle SEED` from the authoring directory after building the specified development image. All direct runs used Linux ARM64, two CPU cores, two threads per numerical library, no network, no GPU, and a 3 GiB cgroup limit. Both pairs matched exactly on every full-precision pooled and local value. The peak below is cgroup memory.

| Log under repair | Seed | Retained | Seconds | Timeout factor | Peak MiB | Reward |
|---|---:|---:|---:|---:|---:|---:|
| final-dev1 | 317405 | 22456 | 39.562 | 15.2× | 782.3 | 1.0 |
| final-dev2 | 317405 | 22456 | 43.269 | 13.9× | 782.1 | 1.0 |
| replay | 1120930608 | 22431 | 30.346 | 19.8× | 776.2 | 1.0 |
| final-unseen1 | 3645482919 | 22433 | 39.999 | 15.0× | 771.9 | 1.0 |
| final-unseen2 | 3645482919 | 22433 | 45.347 | 13.2× | 781.0 | 1.0 |

## Margins

Each cell gives error and 100 × (1 − error / ceiling). Local entries show the largest error under each distinct ceiling. Miss and balanced error rate (BER) share one limit each across all regimes. For each axis, the smallest margin across its applicable limits is binding. The independent Harbor generator differs from the Role A phantoms and has easier reconstruction cases. All comparisons use unrounded values.

| Gate | Axis | Ceiling | Dev | Calibration replay | Unseen | Harbor |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Miss | 0.282 | 0.228253 (19.06%) | 0.237917 (15.63%) | 0.231573 (17.88%) | 0.217923 (22.72%) |
| Pooled | Artifact | 0.199 | 0.153369 (22.93%) | 0.153120 (23.06%) | 0.153623 (22.80%) | 0.131268 (34.04%) |
| Pooled | Spike | 0.355 | 0.292161 (17.70%) | 0.288137 (18.83%) | 0.287261 (19.08%) | 0.273476 (22.96%) |
| Pooled | Boundary | 0.154 | 0.124919 (18.88%) | 0.123580 (19.75%) | 0.123568 (19.76%) | 0.068206 (55.71%) |
| Pooled | Source | 0.288 | 0.234131 (18.70%) | 0.235056 (18.38%) | 0.233395 (18.96%) | 0.144572 (49.80%) |
| Standard max | Artifact | 0.185 | 0.137795 (25.52%) | 0.139235 (24.74%) | 0.154948 (16.24%) | 0.151689 (18.01%) |
| Standard max | Spike | 0.347 | 0.283115 (18.41%) | 0.261734 (24.57%) | 0.271594 (21.73%) | 0.290599 (16.25%) |
| Standard max | Boundary | 0.164 | 0.132491 (19.21%) | 0.137076 (16.42%) | 0.131395 (19.88%) | 0.060468 (63.13%) |
| Standard max | Source | 0.314 | 0.255409 (18.66%) | 0.263985 (15.93%) | 0.254328 (19.00%) | 0.114424 (63.56%) |
| All max | Miss | 0.425 | 0.347661 (18.20%) | 0.353791 (16.75%) | 0.343354 (19.21%) | 0.320568 (24.57%) |
| Stress max | Artifact | 0.281 | 0.217227 (22.69%) | 0.235595 (16.16%) | 0.211611 (24.69%) | 0.156561 (44.28%) |
| Stress max | Spike | 0.519 | 0.423079 (18.48%) | 0.418509 (19.36%) | 0.400984 (22.74%) | 0.342472 (34.01%) |
| Stress max | Boundary | 0.199 | 0.165869 (16.65%) | 0.165024 (17.07%) | 0.159324 (19.94%) | 0.096613 (51.45%) |
| Stress max | Source | 0.362 | 0.293009 (19.06%) | 0.292905 (19.09%) | 0.291072 (19.59%) | 0.223484 (38.26%) |
| All max | BER | 0.122 | 0.097414 (20.15%) | 0.101871 (16.50%) | 0.092904 (23.85%) | 0.062500 (48.77%) |

## Controls

All four scripts in a-controls passed the interface smoke. The strong baseline uses differential analytic traces, two windows, a seven-slope chirp search, sub-bin interpolation, coherent envelope moments, complex spatial regression and multiscale residual spike detection. The static variant uses one channel and fixed support. Pooled errors follow contract order.

| Control | Reward | Pooled errors or rejection | Regimes failing | Failing ≥2 axes |
|---|---:|---|---:|---:|
| nop | 0.0 | Unchanged detector, rejected before scoring | — | — |
| standalone_bypass | 0.0 | Unchanged detector, rejected before scoring | — | — |
| decoupled_or_static | 0.0 | 0.218432 / 0.878611 / 0.422296 / 0.287642 / 0.631488 | 12 | 12 |
| strong_competent_baseline | 0.0 | 0.299589 / 0.311857 / 0.393369 / 0.161446 / 0.289240 | 12 | 8 |

| Regime index | Strong baseline failed axes |
|---:|---|
| 0 | Artifact, Spike |
| 1 | Artifact, Spike, Boundary |
| 2 | Artifact, Spike, BER |
| 3 | Artifact |
| 4 | Artifact |
| 5 | Artifact, Spike |
| 6 | Artifact |
| 7 | Artifact, BER |
| 8 | Artifact, Spike, BER |
| 9 | Artifact, Boundary, BER |
| 10 | Artifact |
| 11 | Artifact, BER |

## Harbor 0.28.0

Both trials have valid rewards, no exceptions and task checksum `efc41377c604ced131875c33740770d65858fe5ea949520bda2a48a37457046f`. Receipts are under `repair/harbor-final/`.

| Trial | Checks passed | Reward | Verifier seconds |
|---|---:|---:|---:|
| bme-315-journalofneu-pyhfo-2-0-a__8eHBrAG | 19/19 | 1.0 | 40.057 |
| bme-315-journalofneu-pyhfo-2-0-a__ApPrRT7 | 4/19 | 0.0 | 33.420 |

The oracle passed all integration checks, including read-only edge inputs, sensitivity, immutability and cross-process determinism. Across 8640 clips, peak pipeline RSS was 332.9 MiB and the slowest batch took 2.823 s. The 600 s verifier limit allows 15.0× the measured duration. These mechanical controls do not establish a frontier agent solve rate.
