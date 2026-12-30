# Role A repair report

## Execution and scope

The paper and repository mapping is in PROVENANCE.md. This CPU-only phantom uses the released numerical decoder without training weights. No inference on patients or diagnostic claims are implied. A read-only comparison with the official function bodies matched all 81 × 200 float32 samples exactly in Docker (equivalence.log).

Each suite contains 3,456 beats across 108 independent recordings with fractional timing, slow and crowded rhythms, alternans, acceleration, motion, heterogeneous noise, reflections, burst faults, rotation, weak secondary vibration and combined disturbance. Opposing directional sensitivities make the two actuator estimates depend on a common, changing posture. A signed 50-channel calibration and quiet trace accompany each recording. The two editable heads operate in an isolated CPU worker. The verifier checks immutable code and renders both estimates and truth through the original parameter scaling, three derivatives and 199 Euler updates. The resulting 6,912 cycles determine T timing, voltage fidelity and the amplitude gate. The measured intervals determine the spans used to assemble the continuous trace.

## Defect regression

The prior oracle scored 0 in Docker (oracle_before.log). Its interval penalty could favor an echo over a valid long gap. The replacement scores joint packet evidence on a counted path with physical bounds, a weak spacing cost and no forcing toward the record mean. It uses time-dependent covariance weighting, fractional response interpolation, echo subtraction and a shared smooth orientation fit with progressively narrower likelihood neighborhoods. It preserves beatwise contraction changes during inversion. On the original frozen 36-record suite, alternans replicate 1 maximum R error dropped from 226.8574 to 3.6337 ms. Alternans means were 1.04820, 1.35755, 1.30081 ms, 0.0148235 and 0.0033341 mV. Pooled RR error was 1.58831 ms (repair/original-oracle-v2). All 36 passed. The final evaluation adds directional gain coupling and six replicates per regime under the same sensor interface.

## Docker measurements

Run bash repair.sh MODEL SUITE RUN after building the authorized dev tag. SUITE is dev or fresh. The latter mounts a separate phantom differing only in the independent RNG root. The pilot seed is separate from both. Independent input validation passed all 216 recordings (repair/bounds.log). The final cycle ceiling was tightened by 0.00005 mV after the first fresh run showed 24.03% margin. This was the only post-holdout adjustment. No seed, observation or estimator changed. Every run uses two CPUs, no network, a 3 GiB cgroup and automatic container removal. The model and thresholds were held fixed across the following runs.

| Suite / model | Reward | Record gates | Regimes passed | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|
| dev-oracle-final1 | 1.0 | 108/108 | 12/12 | 37.53 | 462258176 |
| dev-oracle-final2 | 1.0 | 108/108 | 12/12 | 41.471 | 462442496 |
| fresh-oracle-final1 | 1.0 | 108/108 | 12/12 | 38.682 | 464883712 |
| fresh-oracle-final2 | 1.0 | 108/108 | 12/12 | 43.668 | 464846848 |
| dev-nop-final1 | 0.0 | 0/108 | 0/12 | 8.88 | 379453440 |
| dev-standalone_bypass-final1 | 0.0 | 0/108 | 0/12 | 9.022 | 379195392 |
| dev-decoupled_or_static-final1 | 0.0 | 0/108 | 0/12 | 24.569 | 397615104 |
| dev-strong_competent_baseline-final1 | 0.0 | 102/108 | 1/12 | 27.322 | 399372288 |

The untouched starter and standalone estimator leave the required entry points unimplemented. The static estimator uses a whitened primary matched filter and neutral shape. The strong control embeds Role B’s strong.py unchanged, including covariance whitening, clipping, dual calibration, count-constrained path search, fractional least squares and ratio/delay inversion. It exceeds all five pooled limits. At least two local axes fail in 8 regimes including brady, crowded, alternans, heterogeneous, reflections, rotation, weak_return, mixed.

| Regime | Strong control errors in R, RR, T, wave and cycle order | Failed axes |
|---|---|---|
| fractional | 1.669877, 2.427639, 2.112936, 0.02397234, 0.005125131 | none |
| brady | 1.991513, 2.919559, 2.571448, 0.02246008, 0.00625128 | rr_ms, t_ms |
| crowded | 1.872447, 2.909729, 2.111066, 0.03765428, 0.005738048 | rr_ms, wave_mv |
| alternans | 2.083114, 3.042036, 2.628578, 0.03019834, 0.006869704 | rr_ms, t_ms, cycle_mv |
| acceleration | 1.991312, 2.951683, 2.377447, 0.02914638, 0.006412309 | rr_ms |
| motion | 1.902753, 2.81342, 2.150574, 0.02882425, 0.005860424 | rr_ms |
| heterogeneous | 2.191475, 2.984743, 2.738368, 0.02899637, 0.007096825 | r_ms, rr_ms, t_ms, cycle_mv |
| reflections | 2.205133, 3.01439, 2.836743, 0.02748707, 0.006911539 | r_ms, rr_ms, t_ms, cycle_mv |
| drop_ins | 1.882756, 2.491545, 2.323467, 0.02688104, 0.006822531 | cycle_mv |
| rotation | 2.017354, 2.951857, 2.226838, 0.03114373, 0.006550744 | rr_ms, cycle_mv |
| weak_return | 2.147864, 3.029886, 2.740853, 0.02922441, 0.006655309 | rr_ms, t_ms, cycle_mv |
| mixed | 3.215507, 4.132356, 4.29153, 0.0381248, 0.008506159 | r_ms, rr_ms, t_ms, wave_mv, cycle_mv |
| pooled | 2.097592, 2.972404, 2.592487, 0.02950942, 0.006566667 | r_ms, rr_ms, t_ms, wave_mv, cycle_mv |

## Oracle margins

The margin is the remaining fraction of each upper limit. For minimum spacing it is excess over the minimum divided by the minimum. Ratios use the allowed absolute deviation from unity. Worst selects the largest regime mean separately per axis. The corruption bounds are absolute safety checks. All interface, coordinate, ordering, beat count and immutable code requirements are mandatory with no tolerance. Both repetitions produced identical per-record metrics and gate values, excluding resource observations.

| Scope and axis | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| pooled r_ms | 1.8 | 1.4430796 | 19.83% | 1.4199117 | 21.12% |
| pooled rr_ms | 2.32 | 1.8461834 | 20.42% | 1.8278113 | 21.22% |
| pooled t_ms | 2.18 | 1.7444137 | 19.98% | 1.7261784 | 20.82% |
| pooled wave_mv | 0.025 | 0.020012148 | 19.95% | 0.019625482 | 21.50% |
| pooled cycle_mv | 0.0054 | 0.0043158082 | 20.08% | 0.0042096771 | 22.04% |
| worst r_ms | 2.17 | 1.759236 | 18.93% | 1.6881465 | 22.21% |
| worst rr_ms | 2.7 | 2.1586883 | 20.05% | 2.1046268 | 22.05% |
| worst t_ms | 2.52 | 1.9828742 | 21.31% | 2.0427071 | 18.94% |
| worst wave_mv | 0.0349 | 0.028458983 | 18.46% | 0.027209297 | 22.04% |
| worst cycle_mv | 0.00645 | 0.0052841097 | 18.08% | 0.0049380688 | 23.44% |
| max_r_ms | 16 | 9.0634601 | 43.35% | 7.2504001 | 54.68% |
| min_rr_ms | 450 | 519.58536 | 15.46% | 521.79954 | 15.96% |
| min_ratio | 0.84 | 0.89874962 | 36.72% | 0.93157523 | 57.23% |
| max_ratio | 1.16 | 1.0947929 | 40.75% | 1.0959734 | 40.02% |

Slowest Docker oracle took 43.668 s, giving 13.74× timeout coverage. Peak usage across Docker runs was 464883712 bytes, 85.57% below 3 GiB. Raw logs, rewards and per-record values are in repair/.

Native Harbor 0.28.0 oracle reward was 1.0 with identical family scores. See repair/harbor/final. The task remains anonymous in the public build context. See PUBLIC-HANDOFF.md for the audited hashes.
