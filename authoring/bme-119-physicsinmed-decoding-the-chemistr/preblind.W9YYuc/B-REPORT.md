# Blind verification of paired-cell dosimetry

**Needs Role A repair.** Harbor 0.28.0 produced reward 0.0 for both oracle and nop with zero exceptions. The oracle passed 11 records. Zero-based record 7 failed pulse and turnover, and pooled turnover also failed. The oracle met physical consistency on all 12 records. A separate replay found a −4.98% error on pulse index 20 in record 7. RMS normalized turnover errors by pathway were 0.0174978, 0.01520167 and 0.01307285. Investigate inference near the end of this train and reassess attainable accuracy under the specified noise before release.

## Independence and scope

The public files matched all handoff hashes. The scan found only standard license links and no identifying leaks. The arm64 physics-robotics base runs as root. The upstream water model retains 73 reaction channels, dose-rate-dependent production, chunking and dynamic peroxide, oxygen and acidity. The task is CPU-only. No contract ambiguity required a new grading rule.

The previous tests were set aside unopened in prior.34ZqmN. The independent tests and numeric fixtures were hashed in b-freeze.sha256 before opening the solution. Role A's earlier measurements refer to a different workload. No record was replaced after seeing oracle results.

Each family has two equally weighted records. Flash includes 1 µs exposures, depletion includes a zero-oxygen target, acid and alkaline reach pH 6.4 and 7.6, fractionated includes 0.6 s pulses and long dark intervals, and mixed spans several orders of magnitude in pulse duration. Seeds 119030–119041 set drift, modulated chirps, jitter, detector persistence, noise, dropouts and bursts. All trains deliver 30 Gy over 500 s. The hidden generator writes individual numeric NPY files. Regenerate by running physics.py in tests with an existing fixtures directory under the base image.

The grader uses a clean temporary input and output per process, validates fixed files and chunk ASTs, observes Python calls and module origins during the fixed driver, and checks input integrity. It samples process group RSS every 80 ms against 3 GiB. Sampling can miss short spikes and is not a security sandbox. Missing or malformed outputs, crashes, timeouts and nonfinite values fail closed. No malformed input outside the public record definition is required. Every record and the equal-weight pooled check are mandatory.

Independent LSODA replay with a BDF fallback integrates 15 states and three gross increments from each submitted dose train. A separate all-Radau regeneration across 12 cases found maximum observation differences of 8.2532e-06 sigma and target state, flux and transformed speed differences of 1.7358e-09, 1.4807e-09 and 1.0027e-06. See b-controls/independent/cross.log.

## Native runs and controls

Harbor verifier time was 29.794619 s for oracle and 8.624243 s for nop. The 600 s timeout allows 20.14× oracle time. Trial artifacts are under synth/b-verify-jobs/bme-119-physicsinmed-decoding-the-chemistr-oracle and the corresponding -nop job.

| Run | Passed | Failed | Failed families including pool | Reward |
|---|---:|---:|---|---:|
| Harbor oracle | 11 | 2 | alkaline, pooled | 0.0 |
| Harbor nop | 0 | 13 | acid, alkaline, depletion, flash, fractionated, mixed, pooled | 0.0 |
| nop | 0 | 13 | acid, alkaline, depletion, flash, fractionated, mixed, pooled | 0.0 |
| standalone-bypass | 0 | 13 | acid, alkaline, depletion, flash, fractionated, mixed, pooled | 0.0 |
| static | 0 | 13 | acid, alkaline, depletion, flash, fractionated, mixed, pooled | 0.0 |
| malformed | 0 | 13 | acid, alkaline, depletion, flash, fractionated, mixed, pooled | 0.0 |
| strong | 8 | 5 | acid, alkaline, fractionated, pooled | 0.0 |
| enhanced | 11 | 2 | alkaline, pooled | 0.0 |

Private controls are in b-controls/independent. Nop leaves the starter untouched. The compiled standalone bypass substitutes the driver. Malformed returns either NaN or a short vector. Static replays nominal doses with full chemical integration. Strong reruns the archived winning strategy unchanged with implicit sensitivity transport and robust iteratively reweighted inference including detector nuisance parameters. Enhanced adds a swept-frequency grid search, fitted quadratures and a jitter prior. Both use full target dynamics. The run.sh script takes the control name and uses the local b119-blind image built from environment.

## Accuracy

Headroom equals 100 × (limit − error) / limit. The required minimum is 15%.

| Axis | Scope | Oracle | Limit | Headroom | Archived strong | Enhanced |
|---|---|---:|---:|---:|---:|---:|
| pulse | pooled | 0.0060338227139 | 0.0078 | 22.643% | 0.008337259036 | 0.0067419432888 |
| pulse | worst | 0.012525695004 | 0.01 | -25.257% | 0.017844891627 | 0.013436277197 |
| peroxide | pooled | 0.00035498671009 | 0.00048 | 26.044% | 0.00043501223636 | 0.00038266284646 |
| peroxide | worst | 0.00077474829661 | 0.00081 | 4.352% | 0.00096663961044 | 0.00080207699977 |
| oxygen | pooled | 0.00019475638613 | 0.00032 | 39.139% | 0.00024364769535 | 0.00021250465234 |
| oxygen | worst | 0.00035172979621 | 0.00055 | 36.049% | 0.0004223919237 | 0.00034621435404 |
| acidity | pooled | 0.00024011368883 | 0.00052 | 53.824% | 0.00031892047992 | 0.00028379483925 |
| acidity | worst | 0.00056091417644 | 0.00092 | 39.031% | 0.00072367089802 | 0.00065550518258 |
| turnover | pooled | 0.0072521259105 | 0.007 | -3.602% | 0.0095489325584 | 0.0079933459943 |
| turnover | worst | 0.01536406309 | 0.01 | -53.641% | 0.018279595137 | 0.015430447201 |
| rate | pooled | 0.003272156273 | 0.0056 | 41.569% | 0.0042942029271 | 0.0036491281513 |
| rate | worst | 0.0048226066711 | 0.0079 | 38.954% | 0.0064122684349 | 0.0052806191976 |

| Physical consistency | Maximum | Limit | Headroom |
|---|---:|---:|---:|
| state | 4.453897651e-08 | 2e-06 | 97.773% |
| gross increment | 1.820660794e-08 | 2e-06 | 99.090% |
| transformed speed | 2.941409752e-06 | 0.0002 | 98.529% |
