# Round 0 engineering report

## Scope and execution

This CPU task extends the simulated-evoked path in the pinned source. The two surfaces are irregular corrugated ellipsoids, with outward dipoles, cotangent stiffness, uniform lumped area and 72 retained modes on each 96-vertex surface. A 0.30 S/m homogeneous conductor projects signed currents to a perturbed electrode array. The inversion sees a nominal array. The noise stage uses the upstream topographic projection, zero-baseline padding, covariance sampling and total-power scaling. We then add changing correlated background, drift and finite contact transients before average referencing. The result is 320 ms of 500 Hz EEG, half calibration and half response.

Each suite has 112 independent heads in each of 12 regimes. Cases 00–03 span general recruitment, deep onset, bilateral spread and reduced coverage. Cases 04–07 stress low SNR, fast within-patch latency variation in deep sources, focal bilateral responses with registration error and multiple contact faults. Cases 08–11 cover broad responses with position error, noisy bilateral recruitment, inferior onset and concurrent responses with faults. The exact profiles live in tests/phantom.py. They are simulations, with no patient or surgical decisions and no validation claim about clinical accuracy. The model simplifies tissue boundaries and uses synthetic spatial recruitment instead of the paper’s empirical map library.

## Integration and scoring

The agent extends the adapted prepare_sim_data in utils/simulation.py. It cannot hand in a source matrix. A separate worker receives input arrays without labels and returns bounded numerical arrays over a binary pipe. The grader validates dimensions and finiteness and runs the hash-checked upstream make_sigma and process_evoked_sim adaptation on the original lead field. The latter still whitens data and gain, projects the two hemispheres, solves in mode coordinates, restores amplitude and synthesizes both surfaces. Factorization allows a learned spatial prior. The parent computes all losses on the resulting current map. The untouched starter and an external solver with the starter left intact fail a required integration check. The separate worker avoids ordinary in-process state leakage. As with other same-container tasks it is not a security sandbox.

The contract fixes dipole orientation and units, hemisphere and mode alignment, event sample, complete offline window, differences without padding, spatial kernel, quiet-set strict inequality, power normalization, aggregation and inclusive bounds. No peak selection or ambiguous tie resolution is needed. A small independent check in a-controls/audit.py compares the engine with an augmented least-squares solve and tests signs, null predictions, reference projection and modal span. Separate mechanical tests in validation.log rejected nonfinite traces, a truncated time axis and a changed reconstruction engine with 0.0 each. The numerical cross-check follows.

12 independent cases verified, max engine vs augmented SVD error 2.2315482794965646e-14

## Reference and calibration

The reference uses shrunk baseline covariance, transient detection and alternating repair with multiscale pursuit. Spatial moments initialize a delay fit. A variable projection step jointly adjusts extent and propagation direction while eliminating unknown pulse spectra. The resulting temporal ensemble supplies the modal covariance root. The upstream inverse combines it with the cleaned traces. A pilot exposed a reversed mask in initial smoothing. The correction was calibrated on development cases, and the partial pilot seed was retired before drawing the independent test seed. No fresh labels or generator code enter the reference.

Each lower-is-better margin is 100 × (ceiling − measured) / ceiling. Worst means the largest of the 12 regime means separately for each axis. Pooled means are unweighted over regimes. All means below are displayed at seven decimals. Grading uses unrounded values.

| Suite | Lock | Loss | Measured | Limit | Margin |
|---|---|---|---:|---:|---:|
| dev | pool | Current | 0.2861860 | 0.350 | 18.23% |
| dev | pool | Dynamic | 0.3661056 | 0.449 | 18.46% |
| dev | pool | Leakage | 0.1393965 | 0.172 | 18.96% |
| dev | pool | Scalp | 0.1718739 | 0.212 | 18.93% |
| dev | pool | Localization | 0.0834987 | 0.103 | 18.93% |
| dev | worst | Current | 0.3551993 | 0.433 | 17.97% |
| dev | worst | Dynamic | 0.4259242 | 0.526 | 19.03% |
| dev | worst | Leakage | 0.1529211 | 0.192 | 20.35% |
| dev | worst | Scalp | 0.2028988 | 0.255 | 20.43% |
| dev | worst | Localization | 0.1015393 | 0.128 | 20.67% |
| fresh | pool | Current | 0.2829820 | 0.350 | 19.15% |
| fresh | pool | Dynamic | 0.3641382 | 0.449 | 18.90% |
| fresh | pool | Leakage | 0.1394944 | 0.172 | 18.90% |
| fresh | pool | Scalp | 0.1728739 | 0.212 | 18.46% |
| fresh | pool | Localization | 0.0839864 | 0.103 | 18.46% |
| fresh | worst | Current | 0.3382529 | 0.433 | 21.88% |
| fresh | worst | Dynamic | 0.4191536 | 0.526 | 20.31% |
| fresh | worst | Leakage | 0.1558906 | 0.192 | 18.81% |
| fresh | worst | Scalp | 0.1972958 | 0.255 | 22.63% |
| fresh | worst | Localization | 0.0983686 | 0.128 | 23.15% |

## Reproduction and checks

Development seed 31824 and independently drawn seed 78446026 use separate random streams per head and regime. Each was run twice in clean containers. All 12 regime-wise vectors and both aggregate rows agree across repetitions at the seven decimals logged. The two seeds sample the same regime definitions with new anatomies, currents, electrode positions and noise.

| Run | Reward | Regimes passed | Cases meeting all hard checks | Verifier s | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 12/12 | 1344/1344 | 31.561 | 19.01× | 80.82 |
| dev2 | 1.0 | 12/12 | 1344/1344 | 38.924 | 15.41× | 82.71 |
| fresh1 | 1.0 | 12/12 | 1344/1344 | 33.190 | 18.08× | 80.82 |
| fresh2 | 1.0 | 12/12 | 1344/1344 | 40.920 | 14.66× | 80.02 |

All hard checks have zero violations in every reference run. They cover the module and engine checks, output schema and bounds, finite reconstruction, a 60 nA·m absolute per-entry cap, and the 1.8 projected gain bound. These are binary checks. Timings are measured by the verifier from suite start through worker exit and the memory peak is the Docker cgroup maximum. No CUDA allocations or network access.

## Negative controls

| Control | Reward | Pooled losses in contract order | Failed pooled axes | Failed regimes | Regimes failing ≥2 axes |
|---|---:|---|---:|---:|---:|
| nop | 0.0 | Integration check rejected | — | — | — |
| standalone_bypass | 0.0 | Integration check rejected | — | — | — |
| decoupled_or_static | 0.0 | 0.7643148, 0.8344939, 0.3278988, 0.3212579, 0.2376224 | 5/5 | 12/12 | 12/12 |
| strong_competent_baseline | 0.0 | 0.4825991, 0.6053657, 0.3382120, 0.2336530, 0.1148801 | 5/5 | 12/12 | 10/12 |

The untouched module passes the public smoke test. The separate depth-weighted inverse produces a finite current estimate on the smoke inputs but never plugs into the upstream preparation stage. The static implementation uses shrunk calibration covariance, temporal smoothing and stationary spectral attenuation. The strong implementation uses robust transient interpolation, calibration whitening, a four-scale 768-atom surface bank, shared variance estimation on temporal coefficients, evidence-based pruning, and two posterior-guided artifact refits. It uses the same physical decoder as the reference. These are measured numerical controls. No frontier-model trial is claimed.

### Strong baseline breakdown

| Regime | Current | Dynamic | Leakage | Scalp | Localization | Failed ceilings |
|---|---:|---:|---:|---:|---:|---|
| 00 | 0.3158181 | 0.4084375 | 0.2523589 | 0.1598491 | 0.0733980 | Leakage |
| 01 | 0.4211355 | 0.5286236 | 0.2992984 | 0.2444803 | 0.1124662 | Dynamic, Leakage |
| 02 | 0.4865428 | 0.6047247 | 0.3306921 | 0.2155805 | 0.1041174 | Current, Dynamic, Leakage |
| 03 | 0.4691992 | 0.5906586 | 0.2809608 | 0.2184215 | 0.1059341 | Current, Dynamic, Leakage |
| 04 | 0.5671566 | 0.7040298 | 0.4584848 | 0.2965212 | 0.1454014 | Current, Dynamic, Leakage, Scalp, Localization |
| 05 | 0.4888941 | 0.6162531 | 0.2866572 | 0.2068070 | 0.1130925 | Current, Dynamic, Leakage |
| 06 | 0.4030544 | 0.4994495 | 0.2934525 | 0.2104846 | 0.1002279 | Leakage |
| 07 | 0.5368668 | 0.6850934 | 0.3960813 | 0.2602795 | 0.1341030 | Current, Dynamic, Leakage, Scalp, Localization |
| 08 | 0.4866297 | 0.6096404 | 0.2971354 | 0.2186447 | 0.1077241 | Current, Dynamic, Leakage |
| 09 | 0.5773290 | 0.7206008 | 0.4372527 | 0.2686556 | 0.1361351 | Current, Dynamic, Leakage, Scalp, Localization |
| 10 | 0.4528068 | 0.5693560 | 0.3122778 | 0.2335251 | 0.1089129 | Current, Dynamic, Leakage |
| 11 | 0.5857565 | 0.7275215 | 0.4138919 | 0.2705868 | 0.1370490 | Current, Dynamic, Leakage, Scalp, Localization |

### Replay

From this private directory run `./docker.sh build`, then `./check.sh fresh1 fresh2 dev1 dev2 nop standalone_bypass decoupled_or_static strong_competent_baseline`. The fresh path calls the same grading function with only its seed changed. Development and control runs use tests/test.sh. Each check uses the prescribed development image, offline, with two CPUs, four thread environment variables set to two, and a 3 GiB container limit. Numerical pools are further limited to one thread per process. The actual public Dockerfile installs nothing. The only public test is a shape and finiteness check. The public manifest, private license and exact source mapping accompany this report. Remove the temporary development tag after replay.
