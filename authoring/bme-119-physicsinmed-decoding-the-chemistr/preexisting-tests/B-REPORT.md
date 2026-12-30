# Independent verification of paired-cell dosimetry

**Needs Role A repair.** The archived winning implementation passed all 13 checks on this independent draw. The table below gives the observed separation and the published limits. Keep the task out of release until the public limits and the calibration agree on the required discrimination.

## Public audit and independence

The handoff hashes matched. The public files showed no identifying provenance, local paths or mirror links. The only web links were standard license text. The authorized arm64 physics-robotics image retains root. The fixed upstream chunk, water and mass-action functions drive a 15-state, 73-channel finite-pulse simulation. The contract supplies operator conventions, score definitions and inclusive bounds. No tie-break was needed.

I preserved the previous suite unopened under preblind.W9YYuc, generated independent records and hashed all tests in b-freeze.sha256 before reading the solution. The new records differ from those used for Role A calibration. No ceilings or records changed after freeze. The detector gain scale varies from 3 to 5, a design choice allowed by the unspecified gain range. This high signal level helps explain why a strategy rejected by earlier records can pass this suite.

## Workloads and enforcement

Each pair has equal weight in the 12-record RMS. Every record and the pooled check is mandatory. Seeds 813207 through 813218 drive trend, chirp, jitter, detector mixing and memory, offsets, drift, bursts, random losses and full gate outages. Trains deliver 30 Gy over 500 seconds. In order the pairs test flash exposure down to 1 µs, oxygen depletion, alkaline and acidic shifts reaching pH 7.6 and 6.4, anoxic and nearly anoxic targets, then intermittent beams with dark times up to seconds before final recovery. Widths reach 0.6 s and oxygen reaches 273 µM. The verifier requires no behavior on out-of-contract input.

The offline generator model.py writes numeric NPZ fixtures. The isolated grader imports private operator copies, compares fixed files and chunk syntax, and observes reconstruct, chunk construction, per-span advance and endpoint kernel calls during bench.py. Each launch uses a new process and temporary record. It checks input bytes, output keys, shapes, finite values, positivity, dose conservation and range. It independently integrates each submitted pulse train with LSODA, using polynomial continuation for internal solver trials, and checks states, gross amounts and transformed speeds before accepting the RMS bounds. The 3 GiB guard samples process group RSS every 100 ms and checks peak main-process RSS. Very short child spikes can escape sampling. This is a same-container integrity check with no security isolation from hostile root code.

A separate Radau replay of records 0, 4 and 8 found maximum deviations of 3.872e-6 noise standard deviations, 2.815e-10 µM state, 5.076e-11 µM increment and 1.162e-8 transformed speed, rounded upward. See b-controls/cross.py and cross.log.

## Native execution and controls

Harbor 0.28.0 completed oracle in 28.344507 s and nop in 5.657554 s of verifier time, both with zero exceptions. The 600 s allowance is 21.17 times oracle duration. Native jobs are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes.

Nop preserves the starter stubs. Standalone replaces the driver with a compilable independent output producer and fails integrity. Static replays nominal doses with full chemistry. Malformed alternates wrong shape and NaNs by pulse-count parity. Strong integrates both cells, transports dose sensitivities with a graded implicit scheme, fits a modulated swept carrier with nonlinear least squares, and iterates Huber-weighted dose, offset and drift corrections with jitter regularization. Archived copies a-controls/previous_oracle. All manual runs use fresh offline containers with two CPUs and a 3 GiB memory limit.

| Run | Pass | Fail | Failed record indices | Pool | Reward |
|---|---:|---:|---|---|---:|
| oracle | 13 | 0 | none | pass | 1.0 |
| nop | 0 | 13 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | fail | 0.0 |
| standalone-bypass | 0 | 13 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | fail | 0.0 |
| static | 0 | 13 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | fail | 0.0 |
| malformed | 0 | 13 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | fail | 0.0 |
| strong | 11 | 2 | 4, 8 | pass | 0.0 |
| archived | 13 | 0 | none | pass | 1.0 |

## Quantitative comparisons

| Metric | Oracle | Strong | Archived | Ceiling | Oracle headroom |
|---|---:|---:|---:|---:|---:|
| Pulse pooled | 0.003023038326346 | 0.005106929751841 | 0.003873345074559 | 0.0061 | 50.442% |
| Pulse worst | 0.005510514982341 | 0.009916569734303 | 0.00663180787864 | 0.0081 | 31.969% |
| Peroxide pooled | 0.000163337921386 | 0.000295355700413 | 0.0002181844384104 | 0.00034 | 51.959% |
| Peroxide worst | 0.0002319585771752 | 0.0005864085127912 | 0.0004501876000036 | 0.0006 | 61.340% |
| Oxygen pooled | 7.895834139248e-05 | 0.0001328643520895 | 0.0001092098360687 | 0.00022 | 64.110% |
| Oxygen worst | 0.0001143034944517 | 0.0002409668128058 | 0.000188585184971 | 0.00039 | 70.691% |
| Acidity pooled | 5.848953736004e-05 | 0.0001025238673645 | 8.978731495894e-05 | 0.00029 | 79.831% |
| Acidity worst | 0.0001110819507902 | 0.0002324357789808 | 0.0002331990853272 | 0.00068 | 83.664% |
| Turnover pooled | 0.003751112996757 | 0.006412026301872 | 0.004933962830273 | 0.007 | 46.413% |
| Turnover worst | 0.00694899783569 | 0.01075730888089 | 0.008513710683114 | 0.0106 | 34.443% |
| Rate pooled | 0.001457365003168 | 0.002394535766806 | 0.001929537267294 | 0.0038 | 61.648% |
| Rate worst | 0.001954199606138 | 0.003910331216726 | 0.003127843843049 | 0.006 | 67.430% |
| State | 5.666302982377e-10 | 4.0050651684e-10 | 4.485463667159e-10 | 2e-06 | 99.972% |
| Increment | 1.543563193929e-10 | 1.46079037755e-10 | 5.981022621615e-11 | 2e-06 | 99.992% |
| Transformed speed | 6.959155586239e-07 | 2.768900086991e-08 | 1.14171648169e-06 | 0.0002 | 99.652% |
| total_error | 7.105427357601e-15 | 7.105427357601e-15 | 3.552713678801e-15 | 1e-06 | 100.000% |
| peak_kib | 92844 | 83172 | 84820 | 3145728 | 97.049% |

### Reproduction on alkaline record 4, seed 813211

| Metric | Oracle | Strong | Archived | Ceiling | Oracle headroom |
|---|---:|---:|---:|---:|---:|
| Pulse | 0.003725523269549 | 0.007647991859309 | 0.00663180787864 | 0.0081 | 54.006% |
| Peroxide | 0.0002319585771752 | 0.0005864085127912 | 0.0004501876000036 | 0.0006 | 61.340% |
| Oxygen | 0.0001004660675041 | 0.0002409668128058 | 0.000188585184971 | 0.00039 | 74.239% |
| Acidity | 5.85268602087e-05 | 7.931037305139e-05 | 6.819901711016e-05 | 0.00068 | 91.393% |
| Turnover | 0.00523717896615 | 0.01075730888089 | 0.008513710683114 | 0.0106 | 50.593% |
| Rate | 0.001954199606138 | 0.00369979714464 | 0.003127843843049 | 0.006 | 67.430% |

The strong implementation passed every physical consistency check. It exceeded turnover on alkaline record 4 and pulse RMS on anoxic record 8. Archived passed both, including its worst turnover of 0.008513710683114 on record 4.

## Repair and replay

One possible public recalibration on these fixed records is a pooled pulse maximum of 0.00375 and a pooled turnover maximum of 0.00470. Oracle headroom would be 19.39% and 20.19% respectively. Archived and strong exceed both. A worst peroxide maximum of 0.000290 would also reject archived on record 4 with 20.01% oracle headroom across all records. These are suggestions for Role A to validate on the intended gain range. They were never applied in grading. If the workload will be regenerated, specify a detector gain range and validate across fresh draws before choosing thresholds. Keep the contract and verifier synchronized.

Run from the benchmark root. The Harbor script replaces only the two named job directories.

```bash
id=bme-119-physicsinmed-decoding-the-chemistr
b=authoring/$id/b-controls
sha256sum -c authoring/$id/b-freeze.sha256
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" standalone-bypass static malformed strong archived
docker rmi -f bmebench-b-$id:verify || true
bash "$b/harbor.sh"
python3 "$b/table.py"
```

The complete machine-readable scores are in each manual control's logs/verifier/results.json and the two native trial verifier directories. The hash manifest matched after execution. The temporary verification image tag was removed.
