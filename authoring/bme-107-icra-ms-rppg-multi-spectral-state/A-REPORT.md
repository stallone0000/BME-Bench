# Role A repair and acceptance

The previous frozen Harbor result missed pooled rate and half-second change at 0.1335365754496568 and 0.1629749740837936 bpm. The replacement passed 155/155 checks under the original independent freeze before any recalibration. The new pooled errors are 0.01284847530213852 and 0.01853473528293318 bpm, below the requested 0.08925 and 0.11985. The original ceilings would leave excessive slack. All twelve ceilings were subsequently tightened in the contract and verifier. The independent generator, seeds, worker, scoring equations, verifier launcher and stock files remain unchanged. The original verifier and contract are in repair3. This supersedes earlier workload and margin summaries.

## Execution path

Each clip supplies 160 registered 30 Hz RGB and NIR tile frames. The two cameras have distinct drifting exposure histories. The optical inverse jointly estimates regional pulsation and illumination from log density, suppresses spatial glare and outliers, and propagates camera-specific precision matrices into the exposure fit. A regularized deconvolution initializes common phase. The prior solution smoothed the phase twice using natural splines and approximated regional delays to first order. Differentiation made the result sensitive to smoothing under concurrent modulation.

The repaired solver models rate as a trend plus smooth components spanning the public modulation band. It integrates them into phase, compresses the basis by singular value decomposition and evaluates it at each bed's delayed clock. The fit also estimates gain splines, four delays and harmonic quadratures through both shutters. The rate method refits the restored waves with identity exposure and higher precision, then differentiates common phase analytically at the mean arrival clock. It consumes pulse alone as permitted. It has no case lookup, hidden frequency list or cross-clip cache.

The scorer renders both restored and clean pulse fields through the trusted upstream normalization, 3-D stems, spectral conditioning, four temporal and channel scan blocks and differential head. Response correlation is independently binding. The model also runs between the two workspace calls. The instrument is protected by syntax and byte checks and the worker checks state and input integrity. The private parity run matched 376 checkpoint entries and had maximum relative L2 discrepancy 4.224e-7 over three paired inputs. See PROVENANCE.md and parity.log. These are simulated engineering tolerances with no clinical validity claim.

## Final quantitative gates

Headroom is 100 × (1 − error / ceiling). The largest three-clip mean per axis bounds all 16 regimes. Values are displayed rounded. The gate uses unrounded float64 values.

| Axis | Pooled | Limit | Margin | Worst regime | Mean | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|
| pulse | 0.0018052471522 | 0.00225000 | 19.767% | mixed | 0.0022043065496 | 0.00275000 | 19.843% |
| increment | 0.0027329618776 | 0.00340000 | 19.619% | mixed | 0.0036981941919 | 0.00460000 | 19.604% |
| contrast | 0.0033357191509 | 0.00415000 | 19.621% | mixed | 0.0044143472154 | 0.00550000 | 19.739% |
| response | 2.6318502481e-05 | 0.00003300 | 20.247% | mixed | 7.8865974904e-05 | 0.00009800 | 19.525% |
| rate | 0.012848475302 | 0.01600000 | 19.697% | gain | 0.017286918544 | 0.02150000 | 19.596% |
| change | 0.018534735283 | 0.02300000 | 19.414% | gain | 0.026090002365 | 0.03250000 | 19.723% |

## Clean runs and hard gates

All 48 clip checks, three bitwise replays, integration, execution, 96 regime and six pooled checks passed on every oracle run. Clip checks cover shapes, floating types, finiteness, per-bed variation, pulse range, rate range and immutability. All four oracle records agree exactly on every clip error. The independent audit recomputed the common phase derivative and both rate metrics on 48 clips. See repair3/audit.log. Both starter and installed solution passed the single flat-field smoke test.

| Run | Reward | Checks passed | Verifier s | Sampled peak PSS KiB | Cgroup peak bytes |
|---|---:|---:|---:|---:|---:|
| oracle_frozen | 1.0 | 155 | 47.504560 | 778465 | 776802304 |
| oracle1 | 1.0 | 155 | 47.436651 | 825990 | 777150464 |
| oracle2 | 1.0 | 155 | 33.203519 | 846757 | 778076160 |
| Harbor 0.28.0 | 1.0 | 155 | 49.164914 | 798159 | — |

The 600 s timeout gives 12.20× the slowest final oracle time. Direct ARM64 Docker runs used two CPUs, no network, no GPU and a 3 GiB memory and swap cap. Harbor ran the same task with the declared 4096 MiB allocation. PSS is sampled. Direct Docker runs also report the kernel cgroup high-water mark.

## Private controls

| Control | Reward | Passed | Failed including skipped | Skipped | Failed pooled axes | Regimes failing ≥2 axes |
|---|---:|---:|---:|---:|---|---:|
| nop | 0.0 | 1 | 154 | 153 | unreached | 0 |
| standalone_bypass | 0.0 | 1 | 154 | 153 | unreached | 0 |
| decoupled_or_static | 0.0 | 53 | 102 | 0 | pulse, increment, contrast, response, rate, change | 16 |
| strong_competent_baseline | 0.0 | 53 | 102 | 0 | pulse, increment, contrast, response, rate, change | 16 |
| adaptive_harmonic | 0.0 | 53 | 102 | 0 | pulse, increment, contrast, response, rate, change | 16 |

The untouched starter and unconnected standalone optical module both fail pulse variance. The static control demixes and bandpasses before selecting one spectral rate. The strong baseline uses seven robust spatial fits, inverse-variance fusion through both shutters, third-difference regularization and a sliding three-harmonic chirp fit with spline interpolation. The additional adaptive control uses phase demodulation, local harmonic regression through the camera operators and smoothed phase derivatives. Skipped checks do not count as numerical failures.

Run gate3.sh from this directory with the run names as arguments after building the named development image. All measured results are under repair3, including the native Harbor trial. The oracle_frozen record predates tightening. Reproduction of its exact limits requires the preserved frozen verifier. PUBLIC-HANDOFF.md lists the public hashes.
