# Round 1 validation record

The Round 0 trajectory solved the original task by smoothing the entire sequence, with one sensor preset per episode and an independent final path bank. In this version, measurements arrive one frame at a time through a blocking pipe. Each reply is received before the next input is written. The retained preset can change at a contact exit. The old exposure keeps its original gain and delay across that exit.

The generated target also drives a separate sensor. Its four rectified projections deposit integer charge. Pulse releases consume a fixed amount, residual charge persists and contact sensitivity changes. A common burst affects the analog covariance and the reliability of pulse reports. The receiver has to preserve uncertainty about the episode probe, beat and post-release residual while issuing a distribution for the first heavy traffic frame in a five-beat horizon. It has no opportunity to revise a display or its forecast.

## Device and reference

The paper and official implementation mapping, source hashes and compact fitting details are in PROVENANCE.md. The original encoders, residual transformer and borrowed output decoder still run six noise-conserving transitions. Both the event sensor and the proper waveform score use the locked final bank. Target error compares against an independently held-out clean phantom channel. The pressure guard covers every candidate and probe after the lock. These are synthetic monitor tests with no claim of clinical performance.

Each deployment has 1,024 independent episodes of 16 beats. Together the twelve routes cover 196,608 scored beats at 64 samples per beat. They exercise optical pulse, pressure and ECG translation, interrupted target windows and mixed-channel conditioning. The phantom varies transit, amplitude, reflected waves, QRS morphology, contact loss, delay, gain, spectral interference, burst severity, and memory. Network and weight digests are checked before import. A fresh candidate process receives calibration and observation arrays only. A separate model performs replay with its own mask construction and algebraically distinct path update.

The solution carries a joint distribution over preset, contact, dwell age, morphology, probe and charge. It keeps burst-specific transmission likelihoods separate until applying the event evidence. The forecast integrates survival over all five future beats. The verifier independently computes the reference first-arrival law with a dense contact, age and morphology transition. Small stream checks use direct sums over transitions, including forced contact exit and deterministic burst probabilities, and a repeated reset. The stand-alone cross-check compares both waveform-driven observations and the full forecast table. See logs/crosscheck.log.

## Calibration

The 512-episode pilot preceded the final 1,024-episode design. A first validation passed with only 14.19% Charge headroom on PE→B. I included that run in development calibration. The two calibration seeds were 183719 and 47019263. The final limits are the two runs' mean errors divided by 0.805 for each route or 0.8225 for each pool and rounded to six decimal places. The pool limits are strictly lower than the averages of route limits. The new holdout seed 612743059 was run after freezing all limits. It redraws all episode states, burst histories, reports and noise on the same instruments. It does not test unseen instrument families.

## Measured results

The following runs installed solution/solve.sh in fresh Docker containers. Repeated scores and calibration diagnostics matched exactly at printed full precision for both seeds. The timing columns include inference and verifier wall time. Peak memory is the whole cgroup.

| Run | Reward | Inference s | Verifier s | Peak MiB | 420 / inference | 600 / verifier |
| --- | --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 36.787 | 49.736 | 878.28 | 11.42× | 12.06× |
| dev2 | 1.0 | 39.216 | 51.595 | 876.01 | 10.71× | 11.63× |
| fresh1 | 1.0 | 29.697 | 40.811 | 877.14 | 14.14× | 14.70× |
| fresh2 | 1.0 | 42.700 | 60.120 | 871.22 | 9.84× | 9.98× |

Maximum path replay difference was 1.37e-06. The largest absolute small-stream probability difference was 4.39e-15. All pressure, hook, reset, shape and probability checks passed. The minimum measured time margin including the 550 second watchdog was 9.15×.

| Pooled axis | Cap | Dev | Fresh |
| --- | --- | --- | --- |
| Lead | 0.153266 | 0.126099158 | 0.125887512 |
| Target | 0.242960 | 0.200025823 | 0.199863649 |
| Energy | 0.072111 | 0.059310044 | 0.059392442 |
| Charge | 0.099831 | 0.081658430 | 0.081873094 |
| Joint | 2.315556 | 1.904901939 | 1.908396652 |
| Forecast | 0.217554 | 0.178715577 | 0.177907016 |

Headroom is 100 × (1 − score / limit). All 78 ceilings are mandatory. The observed range was 16.53% to 22.40%. Each cell below gives dev / holdout percentages.

| Route | Lead | Target | Energy | Charge | Joint | Forecast |
| --- | --- | --- | --- | --- | --- | --- |
| P→E | 19.57 / 19.49 | 19.63 / 19.52 | 19.44 / 18.93 | 19.32 / 19.30 | 19.24 / 19.22 | 18.51 / 20.73 |
| E→P | 19.57 / 19.15 | 19.35 / 18.59 | 19.43 / 19.30 | 19.69 / 18.91 | 19.67 / 19.26 | 19.68 / 19.44 |
| PE→B | 19.25 / 18.85 | 19.37 / 19.11 | 19.54 / 17.90 | 22.07 / 16.53 | 20.46 / 16.85 | 20.08 / 19.01 |
| B→E | 19.94 / 19.68 | 19.96 / 20.25 | 19.26 / 19.01 | 19.54 / 18.97 | 19.28 / 18.78 | 19.26 / 21.33 |
| BE→P | 19.16 / 20.91 | 18.91 / 20.25 | 18.91 / 21.35 | 18.18 / 20.67 | 18.09 / 20.26 | 19.03 / 21.84 |
| E→B | 18.83 / 20.27 | 19.29 / 20.00 | 19.22 / 20.32 | 18.90 / 20.27 | 18.81 / 20.11 | 19.25 / 19.30 |
| PE→E | 19.31 / 19.40 | 19.21 / 19.24 | 19.44 / 19.28 | 21.13 / 20.07 | 19.99 / 19.36 | 20.12 / 18.47 |
| B→B | 19.04 / 19.77 | 19.01 / 19.90 | 18.85 / 20.07 | 19.40 / 19.59 | 19.14 / 19.63 | 19.17 / 19.18 |
| PBE→P | 20.07 / 19.16 | 19.76 / 19.10 | 20.61 / 18.64 | 20.58 / 20.38 | 20.26 / 20.42 | 20.32 / 20.38 |
| PBE→B | 20.04 / 18.46 | 19.96 / 18.82 | 20.42 / 17.97 | 19.99 / 19.44 | 19.87 / 18.07 | 19.63 / 19.27 |
| P→P | 19.24 / 19.13 | 19.10 / 19.42 | 19.42 / 19.22 | 19.92 / 20.56 | 19.51 / 18.74 | 20.34 / 20.22 |
| PBE→E | 19.51 / 20.94 | 19.57 / 19.32 | 19.51 / 21.76 | 20.17 / 22.40 | 18.97 / 21.90 | 19.58 / 21.90 |
| Pooled | 17.73 / 17.86 | 17.67 / 17.74 | 17.75 / 17.64 | 18.20 / 17.99 | 17.73 / 17.58 | 17.85 / 18.22 |

## Control evidence

All controls use the same frozen limits, verifier and dev streams. The archived engine and telemetry modules were reconstructed from tracked trajectory patches 10, 11 and 15 on the archived starter. The patch files and recovery digests are in a-controls/r0_winner. The adapter invokes the original generator and the unmodified infer_mass on every available prefix, taking the final beat. It grants the full new conditional law of probe and charge given morphology and grants the complete oracle forecast. It preserves the old morphology marginal. Thus even the upgraded wrapper fails for numerical reasons on scored deployments. It never receives future observations.

The strong baseline runs the joint two-link update and full forecast. Between frames it approximates the state by the product of the front-end marginal and the joint probe-charge marginal. The two-step control retains the full current filter and extrapolates the second conditional hazard geometrically for the last three frames. The decoupled control propagates the charge distribution but uses sampled-link evidence alone. The bypass fills gaps by interpolation or estimates an absent target by the mean input waveform, constructs a probe path and runs the same receiver. Nop uses the untouched starter.

| Control | Reward | Routes missing ≥1 | Routes missing ≥2 | Pooled misses | Route hard passes |
| --- | --- | --- | --- | --- | --- |
| r0_winner | 0.0 | 11 | 10 | Lead, Energy, Charge, Joint | 12 |
| strong_competent_baseline | 0.0 | 7 | 1 | Joint | 12 |
| two_step | 0.0 | 12 | 0 | Forecast | 12 |
| decoupled_or_static | 0.0 | 12 | 12 | Energy, Charge, Joint, Forecast | 12 |
| standalone_bypass | 0.0 | 12 | 12 | Energy, Charge, Joint, Forecast | 0 |
| nop | 0.0 | unimplemented | — | — | — |

| Control | Lead | Target | Energy | Charge | Joint | Forecast |
| --- | --- | --- | --- | --- | --- | --- |
| r0_winner | 0.16149386 | 0.22544180 | 0.09028523 | 0.10547870 | 2.47675696 | 0.17871558 |
| strong_competent_baseline | 0.12883095 | 0.20137638 | 0.06400281 | 0.09433956 | 2.33271764 | 0.19075018 |
| two_step | 0.12609916 | 0.20002582 | 0.05931004 | 0.08165843 | 1.90490194 | 0.28748122 |
| decoupled_or_static | 0.14197210 | 0.20087446 | 0.09194780 | 0.17411024 | 3.82120268 | 0.26337117 |
| standalone_bypass | 0.15026844 | 0.20789403 | 0.09975993 | 0.31157424 | 11.48791133 | 0.71049126 |

| Route | Winner misses | Strong misses | Two-step misses |
| --- | --- | --- | --- |
| P→E | Lead, Energy | none | Forecast |
| E→P | Lead, Energy, Joint | Joint | Forecast |
| PE→B | Lead, Target, Energy, Charge, Joint | Joint | Forecast |
| B→E | Energy, Joint | Charge, Joint | Forecast |
| BE→P | Lead, Target, Energy, Charge, Joint | Joint | Forecast |
| E→B | Lead, Energy, Charge, Joint | Joint | Forecast |
| PE→E | none | none | Forecast |
| B→B | Lead, Energy, Charge | none | Forecast |
| PBE→P | Lead, Target, Energy, Charge, Joint | Joint | Forecast |
| PBE→B | Lead, Energy, Charge, Joint | none | Forecast |
| P→P | Energy | none | Forecast |
| PBE→E | Lead, Energy, Charge, Joint | Joint | Forecast |

## Reproduction and scope

From this private directory run `bash check.sh build`, `bash check.sh oracle check`, `bash verify.sh dev1 dev2 fresh1 fresh2` and `bash controls.sh r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop two_step`. Run `python3 -B audit.py` and `python3 -B report.py` to verify digests, threshold agreement and the recorded control matrix. The strict build tag is `bmebench-a-bme-173-naturemachin-versatile-cardiovascu:r1`. Remove it after verification. All runs use the ARM64 CPU base, no networking, two CPUs, the four specified thread environment settings and 3 GiB with no extra swap. The inner verifier sets single-threaded numerical libraries.

This record covers the development verifier in Docker. Role B owns independent grader design and native Harbor validation. No fresh solver success rate is inferred from these controls.
