# Role A calibration coverage repair

The public contract now requires adequate measurements for every estimated calibration parameter. The private generator checks each realized scan before sending any data to the solver. It uses the true noise scale and excludes both missing samples and impulse hits. No candidate has to identify the impulse flags to determine the locks. All-invalid views are locked exactly at the encoder. All other views must meet both coverage and sensitivity requirements.

| Quantity | Contract | Observed over 12 scans |
|---|---:|---:|
| Ordinary noise SD | 0.0035–0.009 | 0.003700–0.008810 |
| Ordinary bins per unlocked view | ≥85% | ≥85.882% |
| Ordinary views per slice and channel | ≥80% | ≥80% |
| Noise-normalized drift sensitivity | ≥2000 per bin | ≥2115.82 per bin |

For fixed X and C the mean response is affine in D. A drift change of 0.1 bin therefore moves the whitened ordinary measurements by at least 200 in Euclidean norm. The conditional Gaussian standard error from that sensitivity is at most 0.0005 bin. Each shared offset has at least 40 independent ordinary readings across the two sections even at V=24. With X and D fixed the standard error of their mean is at most 0.009/√40. These are conditional diagnostics. Joint recovery is verified empirically on the fixed suite.

The Docker audit in round3/measure.py and coverage.log records the per-scan extrema. It rejects a six-bin view, loss of a channel across both slices or on just one, an insensitive projection with otherwise good coverage, excessive noise and an incorrect missing-view lock. A correct lock passes. No acquisition, RNG draw, solution, prior, score definition or threshold changed in this repair.

## Reconstruction and measurement

The verifier builds two staggered fan-beam systems per acquisition with exact square intersection lengths. Detector drift affects both neighboring bins and the transpose. Each candidate must satisfy support, range and missing-view locks before full-grid forward and transpose probes. On all twelve scans a separate random inner-product check gave maximum discrepancy 7.53e−13. The smoke fixture passed in the final image.

The oracle edits the supplied CTReconstructor and implements the Response backend. It starts with the adapted upstream CG recurrence and fits latent sections, shared offsets and per-view drift jointly with robust heteroscedastic fidelity and progressively sharpened spatial and inter-section penalties. The verifier runs the upstream transformer, conditional and null velocities, linear path and score conversion after every update. The last prior output is scored. All four calls use the same frozen synthetic weights. The CPU version fits the resource envelope without a GPU slot. See PROVENANCE.md for the precise scale and citation.

The final update estimates systematic prior bias from the difference between the previous candidate and its returned prior image. It applies partial compensation before the final prior. On identical revised scans pooled edge RMSE fell from 0.003229 to 0.001848 and projection RMSE from 0.011865 to 0.008024. See round2/pilot.json and feedback.json. No scan identifier or hidden parameters enter the solution.

## Regimes

The suite varies angular sampling, detector coverage, response, tissue interfaces and corruption together. The final case combines a locked view, missing block, drift reversals, persistent excursions, impulses and a changing lesion. Measurement variance still depends on clean attenuation during simulation. Only an estimate based on the corrupted observation is exposed, removing a way to infer the noiseless target from sigma. Each regime has one deterministic paired acquisition. All six individual ceilings are common to all regimes.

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
| oracle1 | 1.0 | 224 | 0 | 41.65 | 748490752 |
| oracle2 | 1.0 | 224 | 0 | 35.914 | 762163200 |
| nop | 0.0 | 2 | 2 | 3.703 | 548888576 |
| standalone_bypass | 0.0 | 2 | 2 | 3.688 | 548843520 |
| decoupled_or_static | 0.0 | 146 | 78 | 11.315 | 743284736 |
| previous_strong | 0.0 | 173 | 51 | 29.322 | 751624192 |
| strong1 | 0.0 | 183 | 41 | 48.236 | 734138368 |
| strong2 | 0.0 | 183 | 41 | 48.353 | 741261312 |

The 600 s timeout allows 14.41 times the slower complete oracle container run. Peak includes file-backed memory. Both oracle runs and both TV runs reproduced their respective 78 errors exactly. Each full run has 48 physics bounds and lock checks, 96 operator probes, 72 individual and six pooled errors, completion and memory. Oracle maximum probe error was 0 against 1e−7. All discrete checks passed in both runs.

The untouched starter and separate LSQR executable leave the engine incomplete. Both fail the forward probe and stop at the transpose reply. Static uses masked CG with fixed encoder and zero offsets. Previous strong uses joint smooth TV. Strong1 and strong2 run the original independent preconditioned joint TV implementation with bounded quasi-Newton iterations, robust dose weighting, paired regularization and prior feedback. Only quantitative checks failed for that method.

Build the task environment with tag bmebench-a-bme-111-ieeetmi-cross-distribution-diffusi:dev. Image ID is sha256:27c38905bb41efa0c767610460e62a969870fa29b64132207b5bd36ee0212bcf. From round3 run `bash run.sh oracle oracle1` or `bash run.sh strong_competent_baseline strong1` with stderr redirected to the corresponding .log. Other controls use their directory names. Each container is removed on exit, offline with two cores and 2800 MiB memory and swap combined. This repair used direct Docker verification. The prior Harbor results apply only to the earlier version.

