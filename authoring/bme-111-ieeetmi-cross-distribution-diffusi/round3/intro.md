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

