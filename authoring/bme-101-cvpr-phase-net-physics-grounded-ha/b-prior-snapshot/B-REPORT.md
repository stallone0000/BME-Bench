# Independent verification decision

**Needs Role A repair.** COMPETENT_BASELINE_PASSES. The independent recursive calibration and three-harmonic local chirp solver in b-controls/chirp earned 1.0 (66/66). Oracle / baseline / ceiling for the tightest baseline comparison and pooled scores are R05 blackout 0.052367045671079394 / 0.05751295351281444 / 0.069, pooled regional 0.12847177965063408 / 0.13915253873420264 / 0.245, pooled pulse 0.025115569961327425 / 0.025264606196814577 / 0.046, pooled slope 0.012922245673926596 / 0.011470599872720344 / 0.025, pooled rate 0.16866117995649965 / 0.17878037935887595 / 0.33, pooled blackout 0.05353004255480656 / 0.05649518462268234 / 0.1.

The calibrated optical fields and short outages let a conventional local quadratic phase fit track the changing rate. The baseline uses online two-coefficient recursive least squares, global sinusoidal correction, capped spatial reweighting, fixed-point inversion of the gate and three Gauss–Newton steps per observation. It accesses only the two public streams. Keep this control in the next calibration round. Test sustained losses and faster clock variation against both implementations before setting new operating points. The result applies to this fixed suite.

## Blind design and integrity

All eight public hashes matched. The public files contained no identified provenance or host leaks. The authorized neuro-signal arm64 image retains root. Existing tests were moved unopened to b-original-tests. The initial freeze preceded solution access. A JSON serialization failure in the first run required converting a NumPy comparison to a Python bool. The two manifests in b-controls record that change. All reported results use the corrected verifier with unchanged recordings and scoring.

The parent checks the workspace firmware digest and executes its private copy on every recording. The upstream spatial softmax and gated residual match the supplied source at lines 207–228 and 275–295 with the benchmark's fixed parameters and causal padding. Each unprivileged worker receives one observation per reply through binary pipes. Spatial outputs are collected before causal batched readout. Each temporal worker call sees only one feature vector. The CPU harness samples combined process memory every 150 ms using PSS with RSS fallback. Sampling can miss brief peaks. The shell reserves time for timeout cleanup and starts with a failing result. This is process separation, not a complete sandbox against malicious Python.

## Native Harbor 0.28.0

| Agent | Reward | Exceptions | Verify seconds | Peak KiB | Passed | Failed |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 0 | 18.903368 | 1497816 | 66 | 0 |
| nop | 0.0 | 0 | 3.999016 | 1349961 | 0 | 1 |

The 600 s budget is 31.74 times the oracle duration. Unrounded oracle margins range from 21.052% to 74.407%. The tightest falls within the preferred 15–24% band.

## Offline control matrix

Each Docker run used two CPUs, 3 GiB, disabled networking and fresh source copies. The archived short-window modules match the Role A archive byte for byte. The strong fixed-frequency solver uses spectral acquisition and weighted harmonic regression. Early interface rejection records only the attempted gate. R01–R12 count separately from the pooled checks.

| Control | Passed | Failed | Failed regimes | Reward |
|---|---:|---:|---:|---:|
| nop | 0 | 1 | unscored | 0.0 |
| standalone-bypass | 0 | 1 | unscored | 0.0 |
| static | 14 | 52 | 12 | 0.0 |
| strong-competent-baseline | 18 | 48 | 12 | 0.0 |
| short-window | 47 | 19 | 12 | 0.0 |
| chirp | 66 | 0 | 0 | 1.0 |
| nan | 0 | 1 | unscored | 0.0 |
| badshape | 0 | 1 | unscored | 0.0 |
| cap | 0 | 1 | unscored | 0.0 |

## Workloads and margins

Each row has two analytic and two driven-tissue recordings with independent random streams seeded by [938271, row index, recording index] using zero-based indices. The 40,320 exposures include moving light patterns, glints, exposure drift, variable visibility, three noisy sites and four disjoint outages per recording. Rank is checked by Cholesky after removing common frame intercepts. Each recording also passes the seven-site feasibility bound. The weighted regional RMS uses latent interference at target time. The remaining errors use the six-frame delay and include the transition from target 119. All means pool individual eligible samples. One failed comparison vetoes reward.

| Regime | Nominal Hz | Excursion Hz | Missing sites | Outage frames | Field scale | Noise scale |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 1.19 | 0.042 | 2 | 4–7 | 0.54 | 0.045 |
| R02 | 1.51 | 0.064 | 7 | 5–8 | 0.57 | 0.066 |
| R03 | 1.72 | 0.053 | 4 | 4–7 | 0.47 | 0.045 |
| R04 | 1.07 | 0.081 | 10 | 7–10 | 0.59 | 0.08 |
| R05 | 1.92 | 0.062 | 5 | 4–7 | 0.53 | 0.052 |
| R06 | 1.38 | 0.096 | 9 | 5–8 | 0.56 | 0.056 |
| R07 | 1.28 | 0.046 | 3 | 4–7 | 0.52 | 0.033 |
| R08 | 2.12 | 0.042 | 6 | 4–7 | 0.51 | 0.047 |
| R09 | 0.97 | 0.075 | 13 | 7–10 | 0.54 | 0.086 |
| R10 | 1.62 | 0.059 | 8 | 5–8 | 0.59 | 0.047 |
| R11 | 1.82 | 0.068 | 10 | 6–9 | 0.51 | 0.06 |
| R12 | 2.22 | 0.083 | 12 | 7–10 | 0.62 | 0.085 |

Margins equal 100 × (1 − oracle / ceiling). Raw JSON in the Harbor trial directories and b-controls/final retains full precision.

| Family | Axis | Oracle | Chirp | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|
| R01 | regional | 0.127365760 | 0.137348373 | 0.271 | 53.00% |
| R01 | pulse | 0.023240136 | 0.020708173 | 0.038 | 38.84% |
| R01 | slope | 0.008212132 | 0.006723632 | 0.017 | 51.69% |
| R01 | rate | 0.169377478 | 0.162086435 | 0.244 | 30.58% |
| R01 | blackout | 0.044500814 | 0.047741315 | 0.076 | 41.45% |
| R02 | regional | 0.128668885 | 0.141245331 | 0.233 | 44.78% |
| R02 | pulse | 0.025160764 | 0.026239732 | 0.044 | 42.82% |
| R02 | slope | 0.012621080 | 0.010772197 | 0.025 | 49.52% |
| R02 | rate | 0.171282846 | 0.196156462 | 0.302 | 43.28% |
| R02 | blackout | 0.050641441 | 0.056316959 | 0.088 | 42.45% |
| R03 | regional | 0.123649485 | 0.132346641 | 0.213 | 41.95% |
| R03 | pulse | 0.025153532 | 0.026296262 | 0.039 | 35.50% |
| R03 | slope | 0.014736580 | 0.011624262 | 0.022 | 33.02% |
| R03 | rate | 0.117663855 | 0.144688825 | 0.272 | 56.74% |
| R03 | blackout | 0.056842328 | 0.058714053 | 0.072 | 21.05% |
| R04 | regional | 0.133335978 | 0.145734808 | 0.281 | 52.55% |
| R04 | pulse | 0.030636521 | 0.025999382 | 0.049 | 37.48% |
| R04 | slope | 0.010393861 | 0.008840952 | 0.023 | 54.81% |
| R04 | rate | 0.252608141 | 0.272923796 | 0.385 | 34.39% |
| R04 | blackout | 0.074660520 | 0.077920980 | 0.125 | 40.27% |
| R05 | regional | 0.127041540 | 0.136548077 | 0.239 | 46.84% |
| R05 | pulse | 0.023690712 | 0.027422761 | 0.042 | 43.59% |
| R05 | slope | 0.015603288 | 0.013834044 | 0.023 | 32.16% |
| R05 | rate | 0.122213427 | 0.152964989 | 0.309 | 60.45% |
| R05 | blackout | 0.052367046 | 0.057512954 | 0.069 | 24.11% |
| R06 | regional | 0.130209370 | 0.141778481 | 0.238 | 45.29% |
| R06 | pulse | 0.024921027 | 0.024845945 | 0.047 | 46.98% |
| R06 | slope | 0.011714951 | 0.009685845 | 0.020 | 41.43% |
| R06 | rate | 0.178302190 | 0.199512556 | 0.416 | 57.14% |
| R06 | blackout | 0.054245525 | 0.054673436 | 0.086 | 36.92% |
| R07 | regional | 0.125702712 | 0.135169651 | 0.229 | 45.11% |
| R07 | pulse | 0.023725783 | 0.022680632 | 0.041 | 42.13% |
| R07 | slope | 0.009870543 | 0.007958859 | 0.015 | 34.20% |
| R07 | rate | 0.139083142 | 0.143337288 | 0.365 | 61.90% |
| R07 | blackout | 0.045357387 | 0.053841741 | 0.077 | 41.09% |
| R08 | regional | 0.121578106 | 0.130774929 | 0.231 | 47.37% |
| R08 | pulse | 0.021843183 | 0.025327823 | 0.040 | 45.39% |
| R08 | slope | 0.014896094 | 0.013837384 | 0.030 | 50.35% |
| R08 | rate | 0.127452938 | 0.110718031 | 0.240 | 46.89% |
| R08 | blackout | 0.045226274 | 0.049017378 | 0.083 | 45.51% |
| R09 | regional | 0.130509770 | 0.140676291 | 0.231 | 43.50% |
| R09 | pulse | 0.028638485 | 0.019939429 | 0.054 | 46.97% |
| R09 | slope | 0.008701563 | 0.006337425 | 0.034 | 74.41% |
| R09 | rate | 0.256707482 | 0.243930573 | 0.410 | 37.39% |
| R09 | blackout | 0.054203924 | 0.044324115 | 0.119 | 54.45% |
| R10 | regional | 0.133895256 | 0.146842583 | 0.248 | 46.01% |
| R10 | pulse | 0.024516103 | 0.026675844 | 0.042 | 41.63% |
| R10 | slope | 0.013195300 | 0.011460989 | 0.021 | 37.17% |
| R10 | rate | 0.161139084 | 0.171097891 | 0.287 | 43.85% |
| R10 | blackout | 0.048112688 | 0.050111514 | 0.094 | 48.82% |
| R11 | regional | 0.124726774 | 0.132626459 | 0.224 | 44.32% |
| R11 | pulse | 0.024269313 | 0.026972012 | 0.047 | 48.36% |
| R11 | slope | 0.014150599 | 0.013484267 | 0.024 | 41.04% |
| R11 | rate | 0.164084254 | 0.151555492 | 0.292 | 43.81% |
| R11 | blackout | 0.047490566 | 0.051947567 | 0.108 | 56.03% |
| R12 | regional | 0.134459374 | 0.147690677 | 0.264 | 49.07% |
| R12 | pulse | 0.024341141 | 0.028511074 | 0.056 | 56.53% |
| R12 | slope | 0.017372012 | 0.017635387 | 0.035 | 50.37% |
| R12 | rate | 0.164019323 | 0.196392214 | 0.360 | 54.44% |
| R12 | blackout | 0.051808455 | 0.060946804 | 0.140 | 62.99% |
| pooled | regional | 0.128471780 | 0.139152539 | 0.245 | 47.56% |
| pooled | pulse | 0.025115570 | 0.025264606 | 0.046 | 45.40% |
| pooled | slope | 0.012922246 | 0.011470600 | 0.025 | 48.31% |
| pooled | rate | 0.168661180 | 0.178780379 | 0.330 | 48.89% |
| pooled | blackout | 0.053530043 | 0.056495185 | 0.100 | 46.47% |
