## Native Harbor and controls

Harbor 0.28.0 used Docker with the shared main container. Both native trials had zero exceptions. The times below come from the trial verifier timestamps. Memory is sampled aggregate RSS for the unprivileged processes, including compilation.

| Run | Passed | Failed | Failed specimen families | Reward | Verify seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 18 | 0 | 0 | 1.0 | 98.645948 | 427.64 |
| nop | 0 | 18 | 6 | 0.0 | 31.523413 | 272.21 |
| bypass | 0 | 18 | 6 | 0.0 | — | 272.29 |
| static | 0 | 18 | 6 | 0.0 | — | 386.70 |
| strong | 0 | 18 | 6 | 0.0 | — | 423.88 |
| malformed | 0 | 18 | 6 | 0.0 | — | 272.49 |

The 600 s harness provides 6.08× the measured oracle time. The internal limit is 565 s.

## Normalized errors

Headroom equals 100 × (1 − oracle / ceiling). Values are rounded only for display. Maximum refers to the largest of the twelve individual scores.

| Axis | Statistic | Oracle | Strong | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|
| geometry | mean | 0.3014024873 | 415.9954372 | 0.45 | 33.02% |
| geometry | maximum | 0.4463883894 | 1677.919443 | 0.627 | 28.81% |
| flux | mean | 0.2812899643 | 596.1590894 | 0.389 | 27.69% |
| flux | maximum | 0.4246026028 | 2662.485842 | 0.592 | 28.28% |
| porosity | mean | 0.2636666297 | 1620.239185 | 0.392 | 32.74% |
| porosity | maximum | 0.3127217686 | 11649.03768 | 0.598 | 47.71% |
| pressure | mean | 0.8340761771 | 61.9813714 | 1.01 | 17.42% |
| pressure | maximum | 0.963043119 | 302.044425 | 1.24 | 22.34% |
| radial | mean | 1.00044772 | 3.847443098 | 1.26 | 20.60% |
| radial | maximum | 1.012718975 | 20.02394095 | 1.28 | 20.88% |
| hoop | mean | 0.9196219704 | 135.9327764 | 1.23 | 25.23% |
| hoop | maximum | 1.204925667 | 529.4721398 | 1.51 | 20.20% |

## Strong control by specimen

| Index | Family | Geometry | Flux | Porosity | Pressure | Radial | Hoop |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | low_cluster | 941.52316 | 615.21908 | 694.36618 | 58.140744 | 2.6998285 | 56.972115 |
| 1 | low_cluster | 159.25585 | 17.265431 | 527.50922 | 6.7994657 | 1.6751304 | 14.618441 |
| 2 | high_cluster | 13.358662 | 46.239131 | 189.49036 | 5.414995 | 0.75869386 | 26.773087 |
| 3 | high_cluster | 1647.1363 | 2662.4858 | 11649.038 | 302.04443 | 20.023941 | 529.47214 |
| 4 | reversals | 33.189535 | 109.85191 | 507.29259 | 93.867459 | 3.2373389 | 42.325398 |
| 5 | reversals | 137.28505 | 590.06354 | 401.90563 | 69.757511 | 2.4993937 | 255.29784 |
| 6 | fast_clock | 102.13292 | 238.487 | 214.50201 | 32.311839 | 2.0966814 | 138.76369 |
| 7 | fast_clock | 59.869182 | 71.134589 | 195.78741 | 20.122299 | 2.6925702 | 34.528268 |
| 8 | slow_clock | 1677.9194 | 2202.7532 | 3922.7897 | 96.46004 | 5.4568623 | 296.02244 |
| 9 | slow_clock | 26.899192 | 11.833641 | 94.28355 | 3.7397596 | 0.84741905 | 12.368382 |
| 10 | edge_dropout | 87.103466 | 263.08176 | 361.85758 | 33.454449 | 3.1545123 | 126.17249 |
| 11 | edge_dropout | 106.27246 | 325.49395 | 684.04832 | 21.66347 | 1.0269456 | 97.879026 |
