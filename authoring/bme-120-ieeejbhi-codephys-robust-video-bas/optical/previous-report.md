# Role A verification after independent repair request

## System and evidence

The 30 Hz registered RGB phantom has tissue and passive sites, density persistence, reflected color, quadratic light, local drift, partial occlusions, digitization and missing frames. Twelve regimes of three independent subjects exercise these effects. No external weights, patient data or training are needed. This evaluates offline phantom reconstruction and does not establish accuracy on patients.

The two required edits supply tile measurements and the pulse estimate. The fixed spatial convolution and sigmoid convert logits to calibrated gain, which feeds the temporal fit. The signal encoder, hard lookup and decoder are used during candidate selection and again independently in the grader. The parent recomputes the spatial and temporal readouts using pristine modules. The standalone control fails the method interface. The original checkout and shipped implementations agree exactly on the spatial gate, decoded waveform, query scores and commitment loss in revised/final/audit.log. The same log records the single smoke fixture. See PROVENANCE.md for the source mapping.

## Repair and calibration

The original oracle reproduced 49/51 and reward zero in revised/oracle_before.log. Reflected color on the worst dropout tile correlated about 0.86 with the target. Strong shrinkage biased the regression toward explaining that interference as pulsatile gain. Lower reflection penalties allow the spatial fit to separate these components. Slower drift splines reduce leakage of low pulse frequencies. A denser phase spline tracks changing speed through gaps while forward modeling persistence. The oracle evaluates a deterministic set of smooth timing perturbations through the actual codec. Selection balances local spectral shift, waveform distortion and code displacement relative to its own inferred pulse. It never sees clean targets or clip identities.

The repair first passed the original frozen verifier in revised/oracle_drift_dev.log. The final solution also passed a separate 51/51 replay in revised/final/oracle_original.log with all eight original verifier hashes checked. The generator, regime membership, public calibration, protected modules, metric definitions and individual bounds are unchanged. To enforce the requested difficulty after the algorithm improved, the final verifier tightens all five pooled ceilings and the representation regime ceiling from 0.210 to 0.200. This goes beyond the fixed-threshold replay requested in B-REPORT.md. No original ceiling was relaxed. The original SHA list remains in blind-freeze.sha256. The final list is revised/final/freeze.sha256. Only grade.py differs within tests. The contract now specifies endpoint and tie conventions and the interface smoke uses 12-bit values.

The oracle used development seed base 91371 and exploratory base 752945 during development. Validation base 3108592 and fresh base 9832165 informed threshold calibration only. Provisional rate 0.140 and map 0.088 left less than 15% margin on those two suites respectively. Blind base 43719221 was first run after the final freeze. Each alternative changes only the RNG base in phantom.py. The four tight pooled axes on development are waveform, slope, rate and representation. On the final blind suite they are waveform, slope, representation and map. Rate on that suite is nonbinding. Individual and regime bounds are independent safeguards. The table includes all margins, including wider ones.

Build the environment with the required dev tag. From this directory run bash final.sh oracle_dev_1, or set suite to the absolute revised/final/blind directory and run bash final.sh oracle_blind_1. Repeat with suffix 2. For controls use their table names. Docker uses linux/arm64, no network, two CPUs and 2800 MiB with no extra swap. The base runs as root and the verifier launches the inference process unprivileged. CPU inference is sufficient. No GPU was requested. The memory figure is the container cgroup high-water mark. These are Docker runs of tests/test.sh, independent of the earlier Harbor jobs.

## Docker verification

|Suite |Run |Checks passed |Reward |Verifier seconds |Container peak MiB |
|---|---|---|---|---|---|
|dev|1|51/51|1.0|14.617|651.83|
|dev|2|51/51|1.0|13.644|652.14|
|fresh|1|51/51|1.0|11.803|651.31|
|fresh|2|51/51|1.0|9.848|648.61|
|validation|1|51/51|1.0|13.080|651.45|
|validation|2|51/51|1.0|14.766|651.62|
|blind|1|51/51|1.0|15.361|649.52|
|blind|2|51/51|1.0|12.685|651.23|

The 600 s timeout covers 39.1 times the slowest verification. All case and family records match exactly within each pair.

## Headroom

Each entry gives error and 100 × (1 − error / ceiling). Regime rows take the largest of 12 means. Physical checks take the largest of 36 clip maxima. All decisions use full precision.

|Scope |Metric |Limit |Dev |Fresh |Validation |Blind |
|---|---|---|---|---|---|---|
|pool|wave|0.13|0.1025530 (21.11%)|0.1022429 (21.35%)|0.0988246 (23.98%)|0.0988458 (23.96%)|
|pool|slope|0.263|0.2095008 (20.34%)|0.2038680 (22.48%)|0.2003603 (23.82%)|0.2002952 (23.84%)|
|pool|rate|0.1445|0.1099206 (23.93%)|0.1142857 (20.91%)|0.1202381 (16.79%)|0.0988095 (31.62%)|
|pool|representation|0.17|0.1342742 (21.02%)|0.1384797 (18.54%)|0.1306922 (23.12%)|0.1366266 (19.63%)|
|pool|map|0.0945|0.0691569 (26.82%)|0.0773245 (18.18%)|0.0685301 (27.48%)|0.0748762 (20.77%)|
|regime|wave|0.19|0.1108562 (41.65%)|0.1136853 (40.17%)|0.1066525 (43.87%)|0.1119818 (41.06%)|
|regime|slope|0.49|0.2339910 (52.25%)|0.2224278 (54.61%)|0.2345511 (52.13%)|0.2348379 (52.07%)|
|regime|rate|0.33|0.1285714 (61.04%)|0.1333333 (59.60%)|0.1571429 (52.38%)|0.1380952 (58.15%)|
|regime|representation|0.2|0.1608122 (19.59%)|0.1497141 (25.14%)|0.1477778 (26.11%)|0.1583269 (20.84%)|
|regime|map|0.3|0.0917000 (69.43%)|0.1133340 (62.22%)|0.1062959 (64.57%)|0.1213193 (59.56%)|
|clip|peak_rate|0.9|0.4000000 (55.56%)|0.4000000 (55.56%)|0.4000000 (55.56%)|0.4000000 (55.56%)|
|clip|amplitude|2.45|1.8305692 (25.28%)|1.8691829 (23.71%)|1.8845597 (23.08%)|1.9006421 (22.42%)|
|clip|change|2|1.5293578 (23.53%)|1.3630080 (31.85%)|1.2314415 (38.43%)|1.2913876 (35.43%)|
|clip|peak_map|1.3|0.2594328 (80.04%)|0.6225717 (52.11%)|0.3816239 (70.64%)|0.7391576 (43.14%)|

## Reported defects

|Check |Original |Repaired |Original limit |
|---|---|---|---|
|dropout/0 peak_map|1.315714103|0.235112601|1.3|
|slow rate|0.338095238|0.114285714|0.33|
|pooled rate|0.242460317|0.109920635|0.25|
|correlated/2 peak_rate|0.900000000|0.200000000|0.9|

## Controls on the shipping suite

|Control |Reward |Passed |Failed |Failed regimes |Pooled violations |
|---|---|---|---|---|---|
|nop|0.0|1|1|early exit|interface|
|standalone_bypass|0.0|1|1|early exit|interface|
|decoupled_or_static|0.0|4|47|12|wave, slope, rate, representation, map|
|strong_competent_baseline|0.0|15|36|12|wave, rate, representation, map|
|alternating|0.0|33|18|8|wave, rate, representation, map|

The strong control fits passive quadratic surfaces, rejects outliers, estimates regional color coupling and rank-one consensus, then fits a persistence-aware chirp with variable phase, amplitude and harmonics by robust nonlinear least squares. Its regime mean failures follow.

- chromatic exceeded representation, map
- dark exceeded representation, map
- quadratic exceeded map
- persistence exceeded representation, map
- dropout exceeded representation, map
- drift exceeded map
- correlated exceeded representation
- weak exceeded representation, map
- occlusion exceeded representation, map
- glare exceeded representation, map
- slow exceeded rate, representation, map
- fast exceeded map

Both the untouched starter and the separate video estimator fail at the missing method interface. The static control uses bandpass filtering and median pooling. The additional alternating solver is the prior independent implementation.
