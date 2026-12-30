# Blind verification · repair required

The competent classical implementation passed 49 of 49 checks on two fresh runs with identical case values. Three of four wrong controls were rejected. The frozen suite does not establish the required discrimination. Preserve these runs for regression testing. Revisit joint optical interference and local color variation during low perfusion and missing frames, then validate separation and oracle margin together before release.

## Public and integration audit

All nine public manifest hashes matched. Source review and byte scans found no identifying provenance or private paths. The authorized neuro-signal arm64 base inherits root. The calibrated spatial gate, learned stride-four encoder, 64-entry quantization and decoder execute on CPU. The task is a real optical inverse problem with specified population statistics, window indexing, FFT ties and inclusive thresholds. No contract ambiguity was identified.

The prior tests were moved unread to preblind-tests. The independent SHA-256 manifest in blind-freeze.sha256 predates oracle access and still matches. Harbor copied the suite into the main container. The grader verifies protected bytes after restoring both stubs, loads those clean modules separately and supplies one acquisition at a time to an isolated seeded worker. It validates shapes, types, finite values, model state and map agreement. It computes both readouts from the frozen calibration. Only valid inputs are generated because malformed acquisitions have no specified output. Invalid submissions fail closed. The 500 s watchdog samples process-tree RSS every 50 ms against 3 GiB. This can miss brief spikes or count shared pages twice. Process separation provides independent scoring within the shared container, without a security sandbox against hostile root code.

## Workloads

Each of 12 families has three independent clips. The seed sequence combines 43782, family ordinal and replicate. Each clip includes amplitude and frequency modulation, harmonics, passive references, a quadratic illumination field, color mixing, sensor persistence, signal-dependent noise and 12-bit rounding. The families emphasize slow rhythm, acceleration, fast rhythm, low perfusion, strong moving shadows, chromatic interference, high persistence, dim exposure, local drift, five-frame losses, repeated glints and patchy perfusion. The 36 clip checks each combine four extrema. Twelve family means and one pooled mean each combine five errors. Every check is mandatory.

## Native Harbor 0.28.0

Jobs are under synth/b-verify-jobs with the task ID and agent suffix. Durations use the native trial timestamps.

| Agent | Reward | Exceptions | Verification s | Trial s | Passed | Failed |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 0 | 7.119513 | 20.781581 | 49 | 0 |
| nop | 0.0 | 0 | 2.560868 | 15.685338 | 0 | 1 |

The 600 s verifier budget is 84.28× oracle verification. Oracle worker time was 5.550855 s with sampled peak RSS of 598077440 bytes.

## Independent controls

Run bash b-controls/run.sh from this directory. Each control receives a clean offline Docker workspace. Early execution failures count as one failed check and no numerical scores.

| Control | Passed | Failed | Reward | Observation |
|---|---:|---:|---:|---|
| nop | 0 | 1 | 0.0 | Starter raises NotImplementedError |
| standalone | 0 | 1 | 0.0 | Compiles standalone green-channel estimator but replaces protected bench.py |
| static | 0 | 49 | 0.0 | Reference-subtracted optical green median with constant gain |
| strong | 49 | 0 | 1.0 | Robust alternating regression and weighted rank-one reconstruction |

The strong control masks chromatic outliers, interpolates gaps, inverts persistence, separates optical directions, bandpasses, fits quadratic illumination from references and alternates robust pulse and gain estimation with bounded color regression. It uses both submitted methods and the unchanged instrument. The first run is retained in b-controls/first-strong.json.

## Continuous limits

Headroom is 100 × (limit − oracle) / limit. Regime and clip rows show each method’s independent worst value across the suite.

| Scope | Metric | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|
| Pooled | Waveform | 0.12447890146049025 | 0.15725566564657434 | 0.212 | 41.284% |
| Pooled | Slope | 0.2792899873986252 | 0.3273913409567213 | 0.37 | 24.516% |
| Pooled | Rate | 0.21031746031746032 | 0.20436507936507942 | 0.52 | 59.554% |
| Pooled | Representation | 0.1537914913288503 | 0.22508254878149878 | 0.292 | 47.332% |
| Pooled | Map | 0.15380006594145101 | 0.1021990209088849 | 0.625 | 75.392% |
| Regime | Waveform | 0.15198998771778988 | 0.18739625176476685 | 0.273 | 44.326% |
| Regime | Slope | 0.39028741969833897 | 0.42258785658260206 | 0.465 | 16.067% |
| Regime | Rate | 0.3095238095238095 | 0.4047619047619047 | 1 | 69.048% |
| Regime | Representation | 0.18236815445148905 | 0.2592800274526789 | 0.397 | 54.063% |
| Regime | Map | 0.18921641821260696 | 0.14976431108597713 | 0.917 | 79.366% |
| Clip | Window rate | 1.0 | 1.0 | 2.5 | 60.000% |
| Clip | Amplitude | 1.8101693389219575 | 1.9936569550358776 | 2.55 | 29.013% |
| Clip | Step | 1.578263146978071 | 1.5929296828652642 | 1.89 | 16.494% |
| Clip | Site error | 0.9112911973643447 | 0.5800241231833392 | 3.87 | 76.452% |
