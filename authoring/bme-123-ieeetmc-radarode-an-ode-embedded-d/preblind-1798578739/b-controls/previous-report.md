# Role B independent verification

**Decision — needs_a_repair.** The independent classical control passes every gate. The supplied oracle fails the alternating-interval regime, including a single 226.86 ms R error. Keep this task out of Round C pending repair.

## Scope and independence

I matched all 12 public files against the handoff hashes and reviewed the contents. No identifying paper, citation, account, host or mirror data appeared in the supplied public files. The Dockerfile uses the authorized arm64 neuro-signal base and inherits root. The supplied PyTorch equations, PQRST parameters, integration loop and cycle assembly directly determine acceptance. The two heads solve a coupled sensor inversion with no training set. The public readout fixes the numerical and tie conventions. I found no scoring ambiguity.

I preserved the pre-existing suite unread under preexisting-tests and built the new suite from the public contract. The frozen hashes are in b-controls/frozen.sha256. I did not inspect solution files. Harbor executed the oracle only after the freeze. No archived prior-round winner was identified in the handoff or authoring directory.

## Hidden design

Each of 12 regimes contributes three independent fixed-seed records of 32 beats. Equal record weights implement the prescribed pooled mean. Every regime also has its own five mandatory limits. The generator varies fractional timing, slow rhythms, crowded beats, alternating intervals, acceleration, correlated motion, heterogeneous receiver noise, unpaired reflections, channel bursts, sensor rotation, weak second returns and combined disturbances. Each calibration has channel-specific phase and polarity. The two packets share orientation and gain. Linear fractional shifts and additive returns follow the calibration table.

An independent bounds check passed for all 36 inputs, including first and last margins, intervals, actuator bounds, dtype, shape and finiteness. The failing alternans record (zero-based replicate 1) starts at 135 samples, ends 159.612697 samples before N and spans intervals of 116.242067–223.919258 samples.

The verifier copies only allowlisted sources, verifies immutable bytes and size, and invokes both evaluation-mode heads under no_grad in a fresh unprivileged fork per recording. Landlock restricts file access. The parent checks worker peak RSS against 3 GiB and receives only raw doubles after type and shape validation. It validates coordinates and ordering, then renders truth and predictions using a separate trusted copy of the supplied solver and readout. Invalid outputs and worker failures score zero. A 590 s outer timeout leaves a default zero reward and a results file. No malformed sensor input is scored because the contract guarantees finite arrays. This CPU task requires no GPU.

## Native Harbor 0.28.0

| Agent | Reward | Verification seconds | Trial seconds | Exceptions | Record checks passed |
|---|---:|---:|---:|---:|---:|
| oracle | 0.0 | 14.536228 | 30.049608 | 0 | 35/36 |
| nop | 0.0 | 5.238178 | 22.026384 | 0 | 0/36 |

The 600 s budget is 41.28 times oracle verification time. Native logs are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes.

## Private Docker controls

| Control | Passed | Failed | Regimes passed | Reward |
|---|---:|---:|---:|---:|
| nop | 0 | 36 | 0/12 | 0.0 |
| standalone-bypass | 0 | 36 | 0/12 | 0.0 |
| static | 4 | 32 | 0/12 | 0.0 |
| strong | 36 | 0 | 12/12 | 1.0 |

Record counts cover interface, coordinates and corruption gates. Family flags additionally include aggregate limits. The untouched starter raises NotImplementedError. The standalone control places the working estimator outside the heads. Direct invocation on alternans replicate 1 returned a 32 × 3 array with maximum R error 4.349030 ms, but the verifier ignored the extra file. The static control recovers timing and sets both actuator estimates to zero.

The strong implementation whitens with quiet covariance, clips outliers, projects onto a dual calibration basis, scores paired peaks, uses count-constrained dynamic programming and fits sub-sample offsets by local least squares. It then inverts the amplitude ratio and inter-packet delay. It uses only public inputs and physical ranges. Reproduce with b-controls/run.sh and the control name after building the environment as b123check. Raw per-record results are retained for all runs.

## Continuous limits

Headroom uses 100 × (limit − oracle error) / limit. The worst regime is selected independently for each metric and implementation. Values below 15% fail the requested margin.

| Scope | Axis | Oracle | Strong | Limit | Oracle headroom |
|---|---|---:|---:|---:|---:|
| pooled | r_ms | 2.1798098274 | 1.5227794848 | 3.35 | 34.93% |
| pooled | rr_ms | 3.7874347526 | 2.0631401133 | 4.02 | 5.79% |
| pooled | t_ms | 2.5707663433 | 1.8807725159 | 3.94 | 34.75% |
| pooled | wave_mv | 0.0269285137 | 0.0216773333 | 0.0465 | 42.09% |
| pooled | cycle_mv | 0.0061474963 | 0.0047489344 | 0.00964 | 36.23% |
| worst regime | r_ms | 6.1759221344 | 2.5806102215 | 4.42 | -39.73% |
| worst regime | rr_ms | 12.3159937974 | 3.1389589407 | 4.82 | -155.52% |
| worst regime | t_ms | 6.6344257804 | 2.8798139273 | 4.8 | -38.22% |
| worst regime | wave_mv | 0.0512218596 | 0.0319522889 | 0.067 | 23.55% |
| worst regime | cycle_mv | 0.0123752458 | 0.0079467873 | 0.0134 | 7.65% |
| extrema | max_r_ms | 226.8574066314 | 11.2244491656 | 22 | -931.17% |
| extrema | min_rr_ms | 521.9861991357 | 522.7355159283 | 450 | 16.00% |
| extrema | min_ratio | 0.9169688821 | 0.8788437312 | 0.805 | 57.42% |
| extrema | max_ratio | 1.1154311476 | 1.1485999617 | 1.195 | 40.80% |
| extrema | rss_kib | 439948.0000000000 | 375024.0000000000 | 3145728 | 86.01% |

For the lower spacing limit the margin is excess divided by the limit. Peak-ratio margins use the allowed deviation of 0.195 from unity. RSS is the maximum worker high-water mark in KiB.

## Repair evidence

The alternating-interval regime alone breaks three oracle regime limits. The control passes even there. Exact values follow in R ms, interval ms, T ms, continuous mV and cycle mV order.

- Oracle — 6.175922134357666, 12.31599379740581, 6.634425780386983, 0.051221859578089536, 0.01237524583339817
- Strong — 1.3147224980977341, 1.8608321646819956, 1.7149517858973888, 0.017993374447305328, 0.004183935823160063

Role A should investigate reflected first packets during short-long alternation and recalibrate the public task difficulty against this estimator. Recheck simultaneous oracle margin and baseline rejection on a fresh independent suite. No thresholds or seeds were changed after observing results.
