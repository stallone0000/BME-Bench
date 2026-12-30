# Role A optical reconstruction repair

## What changed

The spatial fit penalized second-order light at 0.65 and screened large chromatic variations before estimating the light field. This suppressed genuine curvature near corners. The repair decomposes density into achromatic, pulse-direction and reflected-color channels. It uses the achromatic and reflection components to detect occlusions, a shared 0.001 penalty on the six field terms in estimation and covariance, and a zero pulse column at passive sites in both tile regressions. Residual reweighting remains active. The timing fit and hard-code candidate search are unchanged. No clip identity, seed, ground truth, B control, or hybrid replay enters inference.

| Quantity | Previous | Repaired |
|---|---:|---:|
| Pooled gain RMS | 0.1583605263 | 0.0619804405 |
| Light regime gain RMS | 0.8604481872 | 0.0666566691 |
| Light 1 absolute error at (7,0) | 3.6571768169 | 0.1529501323 |
| Light 2 absolute error at (7,7) | 1.3308586577 | 0.0437140963 |

The original submission is preserved under optical/original. The repaired solution first passed 36/36 under the original B ceilings and all nine frozen hashes in optical/frozen. See optical/oracle_trial.log and optical/audit.log. All per-clip scores match the release replay. The original grader, clips, calibration and scoring formulas remain intact. To meet the requested difficulty target, the release tightens ceilings in tests/metrics.py and CONTRACT.md beyond B's request to retain the original thresholds. No ceiling increased relative to B. Check the archived tests against blind-freeze.sha256 and release tests against optical/final.sha256.

## Execution and independence

The 30 Hz registered RGB phantom covers slow and fast pulses, acceleration, quadratic illumination, sensor persistence, reflected color, glare, dropout, weak perfusion, drift, passive patch contamination and combined impairment. Each regime contains three ten-second clips. The 48 tissue sites and 16 passive sites experience changing density and digitization. State advances across gaps. This is an engineering evaluation on simulated inputs with no clinical performance claim.

Each clip requires edits to both upstream classes. The spatial gate maps logits to absolute gain for temporal pooling. The pulse fit models sensor persistence and variable harmonic phase. The calibrated encoder, hard nearest-row substitution and decoder evaluate timing candidates. The parent independently recomputes spatial gain and signal readouts with pristine modules. The upstream parity test in audit-optical.sh found zero difference in the gate, waveform, logits and commitment loss. The single smoke fixture returned shapes (8,8), (300,) and (75,). PROVENANCE.md maps source and paper sections.

The algorithm was frozen before evaluating independent seed bases 93268117 and 73508412. Only the seed offset differs from dev base 593640. These are unseen inputs for the estimator. Ceiling calibration used observed aggregate ranges, including an adjustment of the regime rate ceiling from a preliminary 0.168 to 0.171 after observing 0.142857 bpm. The original B ceiling was 0.330. The post-freeze column refers to the algorithm freeze. All five pooled axes are binding. Discrete window maxima and local safety limits can have extra room on easier draws. The exact scores and all controls are under optical/release. Run bash verify-release.sh to replay.

## Error ceilings and measured headroom

Each entry shows the raw error followed by 100 × (1 − error / ceiling). Worst regime means and individual maxima are taken independently per axis. The last four rows are clip safeguards. The code distance compares 75 discrete selections per clip. Shape, digest, calibration and finite-value checks are exact and all 36 passed on each oracle replay.

| Scope | Error | Ceiling | Dev | Fresh | Post-freeze |
|---|---|---:|---:|---:|---:|
| Pooled | wave | 0.117 | 0.0944772 (19.25%) | 0.0912369 (22.02%) | 0.0939439 (19.71%) |
| Pooled | slope | 0.228 | 0.1822386 (20.07%) | 0.1774009 (22.19%) | 0.1853532 (18.70%) |
| Pooled | rate | 0.12 | 0.0980159 (18.32%) | 0.0924603 (22.95%) | 0.0992063 (17.33%) |
| Pooled | codes | 0.165 | 0.1350575 (18.15%) | 0.1291188 (21.75%) | 0.1260624 (23.60%) |
| Pooled | map | 0.076 | 0.0619804 (18.45%) | 0.0591884 (22.12%) | 0.0621404 (18.24%) |
| Worst regime | wave | 0.131 | 0.1033360 (21.12%) | 0.1028225 (21.51%) | 0.1048440 (19.97%) |
| Worst regime | slope | 0.25 | 0.1981451 (20.74%) | 0.1937355 (22.51%) | 0.2074364 (17.03%) |
| Worst regime | rate | 0.171 | 0.1380952 (19.24%) | 0.1095238 (35.95%) | 0.1428571 (16.46%) |
| Worst regime | codes | 0.186 | 0.1500444 (19.33%) | 0.1420707 (23.62%) | 0.1488974 (19.95%) |
| Worst regime | map | 0.132 | 0.1062985 (19.47%) | 0.1033343 (21.72%) | 0.0917798 (30.47%) |
| Peak | peak_rate | 0.5 | 0.4000000 (20.00%) | 0.3000000 (40.00%) | 0.3000000 (40.00%) |
| Peak | amplitude | 2.4 | 1.8949704 (21.04%) | 1.9222347 (19.91%) | 1.9716027 (17.85%) |
| Peak | step | 1.92 | 1.5159533 (21.04%) | 1.0537712 (45.12%) | 1.2517422 (34.81%) |
| Peak | peak_map | 0.55 | 0.4446417 (19.16%) | 0.3471367 (36.88%) | 0.3845093 (30.09%) |

## Docker verification

The authorized ARM64 CPU base ran offline with two CPUs, 2800 MiB memory and swap limit, read-only source mounts and automatic removal. Memory is the container cgroup peak. Seconds cover tests/test.sh including parent startup. Case records matched exactly across both runs of each suite.

| Implementation | Reward | Passed | Failed | Seconds | MiB | Regimes failing at least two means |
|---|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 0 | 36 | 14.852 | 590.5 | Interface |
| standalone_bypass | 0.0 | 0 | 36 | 10.234 | 590.3 | Interface |
| decoupled_or_static | 0.0 | 0 | 36 | 21.826 | 635.5 | 12 |
| strong_competent_baseline | 0.0 | 0 | 36 | 18.237 | 638.1 | 11 |
| blind_strong | 0.0 | 21 | 15 | 35.021 | 646.6 | 1 |
| oracle_dev1 | 1.0 | 36 | 0 | 44.545 | 655.3 | 0 |
| oracle_dev2 | 1.0 | 36 | 0 | 32.851 | 657.7 | 0 |
| oracle_fresh1 | 1.0 | 36 | 0 | 36.556 | 653.4 | 0 |
| oracle_fresh2 | 1.0 | 36 | 0 | 27.524 | 653.9 | 0 |
| oracle_unseen1 | 1.0 | 36 | 0 | 23.799 | 652.6 | 0 |
| oracle_unseen2 | 1.0 | 36 | 0 | 44.836 | 652.1 | 0 |

The slowest Docker verification leaves 13.38× timeout coverage. The nop and standalone controls leave the required methods unimplemented. The standalone helper estimates chrominance and spectral rate outside the interface. The static method interpolates gaps, subtracts passive medians, bandpasses and estimates gains by projection. The strong numerical control fits a robust quadratic reference surface and reflected color, then applies rank-one consensus and chirp-initialized nonlinear harmonic fitting through persistence. The blind strong control is byte-identical to B's alternating regression with cosine drift and inverse persistence.

| Control | Wave | Slope | Rate | Codes | Map | Pooled violations |
|---|---:|---:|---:|---:|---:|---|
| decoupled_or_static | 0.3364436 | 0.4630923 | 0.7400794 | 0.4257550 | 1.3448086 | wave, slope, rate, codes, map |
| strong_competent_baseline | 0.1499895 | 0.2085703 | 0.2543651 | 0.2059672 | 0.5862846 | wave, rate, codes, map |
| blind_strong | 0.1096144 | 0.1963201 | 0.1511905 | 0.1672703 | 0.0380487 | rate, codes |

| Regime | Strong numerical violations | Blind strong violations |
|---|---|---|
| slow | rate, map | wave, rate, codes |
| fast | wave, rate, codes, map | None |
| acceleration | wave, rate, codes, map | rate |
| light | wave, rate, codes, map | rate |
| memory | wave, rate, codes, map | rate |
| color | wave, rate, codes, map | None |
| glare | rate, map | None |
| dropout | wave, rate, codes, map | None |
| weak | wave, rate, map | rate |
| drift | rate, codes, map | None |
| references | map | None |
| combined | wave, rate, codes, map | None |

## Harbor 0.28.0

Release trials used the local task path, shared main container and CPU execution. Native oracle case records match the Docker release exactly.

| Agent | Trial | Reward | Passed | Verifier seconds | Exceptions |
|---|---|---:|---:|---:|---:|
| oracle | bme-120-ieeejbhi-codephys-robust__9o6WWMv | 1.0 | 36/36 | 31.4741 | 0 |
| nop | bme-120-ieeejbhi-codephys-robust__Cjp3JkK | 0.0 | 0/36 | 19.4211 | 0 |
