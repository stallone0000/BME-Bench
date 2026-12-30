| Regime | N | Views | Bins | Joint TV failed axes |
|---|---:|---:|---:|---|
| wrap | 48 | 40 | 79 | attenuation, edge, projection |
| wide_pitch | 56 | 36 | 69 | attenuation, edge, change, drift, stripe |
| dropout | 48 | 32 | 81 | attenuation, edge, drift, projection |
| sparse | 48 | 24 | 73 | attenuation, edge, change, drift |
| stripe | 64 | 36 | 99 | attenuation, edge, stripe, projection |
| soft | 56 | 34 | 91 | attenuation, edge, projection |
| impulse | 48 | 30 | 77 | attenuation, edge |
| sharp | 64 | 38 | 95 | attenuation, edge, change |
| change | 56 | 32 | 87 | attenuation, edge, projection |
| large | 72 | 40 | 109 | none |
| drift | 48 | 32 | 83 | attenuation, edge |
| compound | 56 | 30 | 85 | attenuation, edge |

## Error budgets

Headroom is 100 × (1 − error / ceiling). Worst uses each method's maximum across the twelve acquisitions. The pooled error is the mean of acquisition errors.

| Axis | Scope | Ceiling | Oracle | Joint TV | Headroom |
|---|---|---:|---:|---:|---:|
| attenuation | pooled | 0.0022 | 0.00176907869541 | 0.00365479980279 | 19.59% |
| attenuation | worst | 0.0027 | 0.00215048925369 | 0.00471223751722 | 20.35% |
| edge | pooled | 0.0023 | 0.00184843083488 | 0.00414973944193 | 19.63% |
| edge | worst | 0.0029 | 0.00232357520619 | 0.00564944087593 | 19.88% |
| change | pooled | 0.00082 | 0.000656025140907 | 0.000944927853685 | 20.00% |
| change | worst | 0.0011 | 0.000889068115926 | 0.00129225888195 | 19.18% |
| drift | pooled | 0.00061 | 0.000485664247382 | 0.000674996533156 | 20.38% |
| drift | worst | 0.00083 | 0.000664181098203 | 0.00110644494851 | 19.98% |
| stripe | pooled | 0.0185 | 0.0148596719325 | 0.022953565115 | 19.68% |
| stripe | worst | 0.036 | 0.0286103768276 | 0.0385630470806 | 20.53% |
| projection | pooled | 0.01 | 0.00802417055037 | 0.0122354254818 | 19.76% |
| projection | worst | 0.0119 | 0.00949637848704 | 0.013826540082 | 20.20% |

## Docker verification

| Run | Reward | Pass | Fail | Seconds | Cgroup peak bytes |
|---|---:|---:|---:|---:|---:|
| oracle1 | 1.0 | 224 | 0 | 29.878 | 777068544 |
| oracle2 | 1.0 | 224 | 0 | 30.032 | 769380352 |
| nop | 0.0 | 2 | 2 | 2.956 | 548343808 |
| standalone_bypass | 0.0 | 2 | 2 | 2.787 | 548663296 |
| decoupled_or_static | 0.0 | 146 | 78 | 9.218 | 750264320 |
| previous_strong | 0.0 | 173 | 51 | 24.547 | 731181056 |
| strong1 | 0.0 | 183 | 41 | 41.7 | 766595072 |
| strong2 | 0.0 | 183 | 41 | 39.475 | 775241728 |
| regression | 1.0 | 224 | 0 | 25.159 | 639086592 |

The 600 s timeout allows 19.98 times the slower complete oracle container run. Peak includes file-backed memory. Both oracle runs and both TV runs reproduced their respective 78 errors exactly. Each full run has 48 physics bounds and lock checks, 96 operator probes, 72 individual and six pooled errors, completion and memory. Oracle maximum probe error was 0 against 1e−7. All discrete checks passed in both runs.

The untouched starter and separate LSQR executable leave the engine incomplete. Both fail the forward probe and stop at the transpose reply. Static uses masked CG with fixed encoder and zero offsets. Previous strong uses joint smooth TV. Strong1 and strong2 run the original independent preconditioned joint TV implementation with bounded quasi-Newton iterations, robust dose weighting, paired regularization and prior feedback. Only quantitative checks failed for that method. Regression uses the original Role B acquisition generator with the new limits and oracle.

Build the task environment with tag bmebench-a-bme-111-ieeetmi-cross-distribution-diffusi:dev. Image ID is sha256:52cc5c9336ce4eb220289de8b09ba684ee7cf2342fc3b2c0c795cf934c502796. From round2 run `bash run.sh oracle oracle1` or `bash run.sh strong_competent_baseline strong1` with stderr redirected to the corresponding .log. Other controls use their directory names. Use `bash regression.sh oracle regression` for the historical suite. Each container is removed on exit, offline with two cores and 2800 MiB memory and swap combined. This repair used direct Docker verification. The prior Harbor results apply only to the earlier version.

