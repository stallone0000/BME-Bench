# Role A engineering report

## Scope and execution

The linked full text and verified Git checkout are mapped in PROVENANCE.md. No prior B or C report existed. The seed requests imaging-gpu. The authorized imaging image runs this reduced deterministic inverse problem comfortably on two CPU cores, so the Harbor task reserves zero GPUs. No compose override, package install, private patient data, external fitting toolbox, model download or network call is needed. The local Harbor 0.28.0 Task constructor validated the bundle. All timings and rewards below are direct Docker runs of the Harbor scripts.

Each case contains a synthetic brain section with white and gray matter contrasts, ventricular fluid, focal changes, spatially varying water linewidth, residual B0 and unsaturated signal. The generator varies tissue correlation length, focus count, noise, translation range and trajectory, missing pixels and strips, field strength and ghost contamination. A regime contains three independent slices with grids of 44 × 48 or 48 × 46. The 97-frequency reference cube alone occupies about 1.6 MiB in double precision. Only 21, 29 or 39 frames, their validity masks, calibration, M0, noise level and inaccurate navigators enter the solver. No target or lesion mask is supplied.

The scanner fits an extended upstream INR class. The reference uses robust translation alignment with multiple initial displacements, estimates circular ghosts from background violations, and jointly optimizes the six-channel tissue field and translations by differentiating a masked robust scanner residual plus anatomically weighted spatial penalties. Relative changes in B0 are penalized independently of reference contrast. The reference uses the extracted upstream pool kernel at every objective evaluation. It does not train the paper's full hash network. Its fixed physical decoder permits direct quantitative map assessment. No stochastic convergence is required.

The grader loads the two byte-checked physical modules separately from the worker. The worker calls networks.INR.fit_scan and emits two typed arrays per scan. Every submitted field goes through PoolBank.forward on 97 offsets and the released nd_linear_interp on measured offsets. Fixed profiles use half of the input FWHM. The comparison path synthesizes targets with independent NumPy profiles and SciPy order-one shifts. No candidate-supplied volume, metric or reward is accepted. The upstream sampling lists are also on the generator path. The worker separation guards against accidental in-process changes. It is not a security boundary against an agent with root in the same container.

## Calibration and repeatability

The initial scalar-alignment fit could remain on the wrong side of a pixel boundary. A coarse two-axis search fixed the resulting scanner error. Ghost correction removed substantial metabolite bias. After development, the first independent suite passed but had excess headroom on two worst-regime measures. Limits were tightened and a separate blind seed was drawn after the final freeze. No synthesis parameters are passed to the fitter. Each private test tree differs from the shipped grader only by seed. The locked runs below include two new runs on all three suites.

All six errors use the public 1000 × RMSE convention. Headroom is 100 × (limit − error) / limit. Worst means the largest of twelve regime means for each axis. Pooled and worst are binding independently. Rows show error and headroom.

| Lock | Axis | Limit | Dev | First independent | Post-freeze blind |
|---|---|---:|---:|---:|---:|
| pooled | Spectrum | 3.09 | 2.54142 (17.75%) | 2.50002 (19.09%) | 2.52527 (18.28%) |
| pooled | Detail | 3.70 | 3.03315 (18.02%) | 3.02533 (18.23%) | 3.03161 (18.06%) |
| pooled | APT | 4.50 | 3.70921 (17.57%) | 3.64860 (18.92%) | 3.71112 (17.53%) |
| pooled | NOE | 3.54 | 2.92650 (17.33%) | 2.87090 (18.90%) | 2.90530 (17.93%) |
| pooled | MT | 3.84 | 3.23733 (15.69%) | 3.10859 (19.05%) | 3.21215 (16.35%) |
| pooled | Acquisition | 2.41 | 1.97530 (18.04%) | 1.96702 (18.38%) | 1.95099 (19.05%) |
| worst | Spectrum | 3.71 | 3.04311 (17.98%) | 3.00046 (19.13%) | 3.00899 (18.90%) |
| worst | Detail | 4.41 | 3.64915 (17.25%) | 3.56929 (19.06%) | 3.59803 (18.41%) |
| worst | APT | 6.25 | 5.17084 (17.27%) | 5.20897 (16.66%) | 5.19450 (16.89%) |
| worst | NOE | 4.28 | 3.57586 (16.45%) | 3.37821 (21.07%) | 3.50048 (18.21%) |
| worst | MT | 5.06 | 4.23481 (16.31%) | 3.93120 (22.31%) | 4.05918 (19.78%) |
| worst | Acquisition | 2.98 | 2.46391 (17.32%) | 2.42086 (18.76%) | 2.45467 (17.63%) |

| Suite and seed | Rewards | Verifier seconds | Peak cgroup MiB | Identical output SHA-256 in both runs |
|---|---|---|---|---|
| dev 5031 | 1.0 / 1.0 | 30.466 / 25.257 | 747.65 / 751.34 | `5f71ab913fc20ce5765b4e90048fd8c2ae15e2ed95aabd7cca9f389203c9777c` |
| fresh 4004893560 | 1.0 / 1.0 | 37.346 / 27.939 | 754.34 / 750.99 | `ad65ddfe25234eaa193321915134927372e14026e139911264b6c672683be4d0` |
| blind 3525143174 | 1.0 / 1.0 | 37.467 / 29.068 | 747.86 / 750.46 | `6949f8176830f440bd312fff78b6a7e356c1706d9f854251aa9df8ef69b96af6` |

Observed headroom ranges from 15.69% to 22.31%. The slowest verifier took 37.467 s, giving 16.01× timeout coverage. Maximum cgroup memory.peak was 754.34 MiB, including both worker and scorer. GPU use was zero. Each digest covers the ordered double-precision tissue and pose output bytes across all 36 slices.

Hard checks are binary. All 36 slices per run passed array type, shape, finiteness, exact support, pose limits, pool bounds, attenuation sum, dense physical signal and integration checks. No percentage slack is assigned to binary requirements. Locked audit logs record 108 truth round trips with all six errors below 1e-9. Deliberate support, bound, pose, NaN, sum and shape mutations were rejected. Smoke passed. One schema-only fixture is public.

## Negative controls

Each control in a-controls ran in its own container on the development suite. Error columns follow the public contract order. A dash indicates rejection before output scoring.

| Control | Reward | Pooled errors | Failed pooled axes | Regimes failing at least two caps |
|---|---:|---|---:|---:|
| nop | 0.0 | — | — | — |
| standalone_bypass | 0.0 | — | — | — |
| decoupled_or_static | 0.0 | 38.33514024, 31.39853270, 20.88694917, 23.47759913, 53.63230391, 53.73882069 | 6 | 12 |
| strong_competent_baseline | 0.0 | 5.49723223, 5.51116034, 3.95792830, 3.48960726, 6.54574440, 4.85387340 | 4 | 12 |

The untouched workspace fails at the missing method. The standalone solver successfully writes both arrays on the smoke input but leaves the model unchanged and fails at the same call. Static fitting uses navigator alignment followed by fixed-width ridge inversion. The strong solver shares the reference's multistart alignment, robust refinement and ghost estimation. It solves a masked sparse graph-regularized deconvolution for each frame, fits all six parameters via confidence-weighted robust Gauss–Newton iterations with priors and adds bilateral anatomical shrinkage. It meets the pooled APT and NOE limits. Its separate inversions lose spatial and spectral fidelity and violate both spectral and acquisition limits in every regime.

| Regime | Spectrum | Detail | APT | NOE | MT | Acquisition | Caps failed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.37667 | 4.55458 | 3.62663 | 3.20378 | 5.42096 | 4.25288 | 4 |
| 2 | 5.61555 | 5.70204 | 3.70361 | 3.39278 | 6.63322 | 5.31977 | 4 |
| 3 | 6.26163 | 6.04577 | 4.31711 | 3.68415 | 7.28376 | 4.78641 | 4 |
| 4 | 5.77167 | 5.87777 | 4.15843 | 3.56041 | 7.13354 | 5.25851 | 4 |
| 5 | 4.03145 | 3.93982 | 3.00017 | 2.94414 | 4.78267 | 4.09061 | 2 |
| 6 | 5.73540 | 5.80911 | 4.30224 | 3.34792 | 6.46032 | 4.97533 | 4 |
| 7 | 5.09653 | 4.91814 | 3.96876 | 3.94327 | 6.70755 | 4.76106 | 4 |
| 8 | 7.03393 | 7.28639 | 4.82980 | 4.10081 | 8.26396 | 5.86164 | 4 |
| 9 | 5.40773 | 5.23804 | 3.50994 | 3.29321 | 6.05147 | 4.37197 | 4 |
| 10 | 5.61227 | 5.52211 | 4.48360 | 3.56944 | 7.05793 | 5.21381 | 4 |
| 11 | 5.19261 | 5.28064 | 3.86190 | 3.33588 | 6.36210 | 4.90632 | 4 |
| 12 | 5.83136 | 5.95950 | 3.73293 | 3.49950 | 6.39145 | 4.44816 | 4 |

## Reproduction and limits

Build the authorized dev tag using the task environment as context. Run trial.sh with a log stem and dev, fresh, blind or a control name. Locked logs preserve the original evidence. The helper disables networking and applies two cores, the four requested thread environment variables, 3 GiB memory and swap ceiling, and automatic container removal. The solution restricts small numerical kernels to one thread to reduce scheduling overhead. The status reflects mechanical discrimination against these controls. No frontier-agent solve rate or clinical performance has been measured. See PROVENANCE.md for upstream release and licensing caveats.
