# Round 0 engineering report

## Scope and critical path

The pinned repository implements a viable offline spectral inverse problem. The journal metadata and the prefetched preprint are distinguished in PROVENANCE.md. This benchmark retains the physical decoder, condition-dependent spectral background and probabilistic amplitude interpretation. It replaces training with a deterministic inverse extension. It makes no claim to replicate in vivo performance or scanner throughput.

The 12 acquisition regimes each have three independent 16×16 patches, totaling 9,216 voxel spectra per run. The forward model uses complex 512-sample multiplets, a co-shifted broad component, field-dependent decay and phase, a conditional natural spline, thermal noise and sparse gross errors. The hidden generator varies anatomy, tissue contrasts, unlabelled foci, sensitivity, noise, shim gradient, phase, broadening, corruption and background structure. Each panel shares a physical setting across its patches while spline complexity changes. All nominal acquisition settings are in tests/phantom.py. Each test is a spatial field inference problem with unknown nuisance and tissue parameters.

The worker calls the edited Engine.predict_ensembles and Encoder_Model on observed arrays. Only those two submission files are copied. The grader validates raw member arrays and computes the physical prediction itself. Its hash-checked core routes both synthesis and submitted estimates through model_decoder, get_model_parameters, lc_met, lc_mm, inputSig and the adapted natural cubic interpolation. Ensemble reduction includes the original weighted population variance code. The solution subclasses this same decoder and uses its basis, grid and condition-specific design in a vectorized differentiable spectral model. No submitted reconstruction or claimed score is trusted. A standalone fitter left beside the starter cannot participate. Private audit.py compared each condition with a direct Fourier matrix, checked ensemble moments, known-truth metrics and invalid parameter rejection. The one public smoke case checks shapes only.

## Inference and discrimination

The reference initializes a shift and phase dictionary search in a projected space. Robust joint Gauss–Newton updates fit concentrations and the nuisance line shape while comparing four spline complexities. A linearized per-voxel covariance couples overlapping resonances, spline ordinates and field parameters. The spatial update combines tissue effects, coil-scaled concentration variation, field trends and locally correlated spline residuals. A block-preconditioned conjugate gradient solve preserves the cross-parameter likelihood. Iterative reweighting feeds spatial estimates back into contamination rejection. The reported variance is a marginal approximation. One ensemble member suffices.

A development run exposed an unstable inverse. The final model regularizes the normal matrix by 1e−7 and symmetrizes its inverse. Early tests also exposed unstable low-reference ratios. Final ratio errors are weighted by true tCr in both the contract and verifier. Dev seed 674291 and an exploratory seed were used for calibration. Seed 116755172607286 was drawn after the final thresholds were fixed. Only the seed differs in independent/. No parameter changes between suites.

## Oracle evidence

Headroom is 100 × (1 − error / limit). Worst is the maximum regime mean on each axis. Display values are rounded. Logs in final/ retain full precision. Both consecutive runs on each suite have identical per-regime, pooled and worst score lines.

| Lock | Axis | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | Amplitude | 0.0487 | 0.0397628 | 18.35% | 0.0396779 | 18.53% |
| pooled | Ratio | 0.06 | 0.0491107 | 18.15% | 0.0488150 | 18.64% |
| pooled | Field | 0.258 | 0.2082920 | 19.27% | 0.2055672 | 20.32% |
| pooled | Background | 0.295 | 0.2371096 | 19.62% | 0.2377434 | 19.41% |
| pooled | Spectrum | 0.329 | 0.2673092 | 18.75% | 0.2666373 | 18.96% |
| pooled | Uncertainty | 0.026 | 0.0212215 | 18.38% | 0.0211150 | 18.79% |
| worst | Amplitude | 0.053 | 0.0418222 | 21.09% | 0.0433763 | 18.16% |
| worst | Ratio | 0.066 | 0.0516078 | 21.81% | 0.0520637 | 21.12% |
| worst | Field | 0.288 | 0.2280226 | 20.83% | 0.2190558 | 23.94% |
| worst | Background | 0.358 | 0.2875639 | 19.67% | 0.2895113 | 19.13% |
| worst | Spectrum | 0.381 | 0.3113204 | 18.29% | 0.3026175 | 20.57% |
| worst | Uncertainty | 0.0284 | 0.0224523 | 20.94% | 0.0228398 | 19.58% |

All four oracle runs satisfy the discrete gates with zero schema, nonfinite, positivity, padding, weight, knot or field-bound violations. Every run completed all 36 patches. These are exact pass/fail tests without a continuous margin.

## Docker runs

Built environment/ with the requested dev tag on the authorized ARM64 image. No extra packages or CUDA allocation. The CPU path fits the limits so the GPU template was omitted. Private run.sh sets two CPUs, the four thread caps, 3 GiB memory, no networking and automatic removal on every run. Numerical kernels use one thread in the worker. Timings below cover the grade.py process from main entry to verdict, including worker startup, synthesis and scoring, excluding container and grader imports. Memory is the container cgroup peak including setup and imports. The Docker runs invoke the installed solution or control and the actual tests/test.sh reward path.

| Run | Reward | Seconds | Peak MiB | 600 s / time | Failed pooled axes | Regimes failing ≥1 / ≥2 axes |
|---|---:|---:|---:|---:|---|---|
| dev-1 | 1.0 | 24.155 | 726.2 | 24.8× | None | 0 / 0 |
| dev-2 | 1.0 | 24.595 | 724.4 | 24.4× | None | 0 / 0 |
| independent-1 | 1.0 | 28.227 | 728.4 | 21.3× | None | 0 / 0 |
| independent-2 | 1.0 | 21.882 | 727.3 | 27.4× | None | 0 / 0 |
| nop | 0.0 | 3.863 | 650.0 | 155.3× | Amplitude, Ratio, Field, Background, Spectrum, Uncertainty | 12 / 12 |
| standalone_bypass | 0.0 | 3.834 | 646.5 | 156.5× | Amplitude, Ratio, Field, Background, Spectrum, Uncertainty | 12 / 12 |
| decoupled_or_static | 0.0 | 13.239 | 717.0 | 45.3× | Amplitude, Ratio, Field, Background, Spectrum, Uncertainty | 12 / 12 |
| strong_competent_baseline | 0.0 | 21.207 | 717.6 | 28.3× | Amplitude, Ratio, Field, Background, Uncertainty | 8 / 5 |

The untouched starter emits nominal constants. The bypass supplies a separate nonlinear spatial fitter without modifying the workspace integration. The decoupled control performs robust spectral fitting, model selection and Fisher uncertainty independently per voxel. The strong control uses the same dictionary search, robust nonlinear update and pooled complexity selection as the reference. It further applies inverse-variance tissue and trend regression, adaptive spatial Gaussian filtering, estimated local high-frequency power, uncertainty propagation and three rounds of residual feedback. It honors the bounds and interfaces. Its marginal spatial correction loses information carried by correlations among amplitude, linewidth and background errors.

### Strong control by regime

| Regime | Amplitude | Ratio | Field | Background | Spectrum | Uncertainty | Failed ceilings |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.0492180 | 0.0540798 | 0.2482309 | 0.2596865 | 0.3061304 | 0.0253207 | None |
| 2 | 0.0574137 | 0.0668649 | 0.3126824 | 0.3234389 | 0.3243357 | 0.0295507 | Amplitude, Ratio, Field, Uncertainty |
| 3 | 0.0618380 | 0.0681324 | 0.2973520 | 0.3334491 | 0.3181998 | 0.0306228 | Amplitude, Ratio, Field, Uncertainty |
| 4 | 0.0568104 | 0.0640920 | 0.3162292 | 0.3009055 | 0.2997774 | 0.0287990 | Amplitude, Field, Uncertainty |
| 5 | 0.0628269 | 0.0648440 | 0.3393731 | 0.3943719 | 0.3328700 | 0.0308998 | Amplitude, Field, Background, Uncertainty |
| 6 | 0.0518431 | 0.0635958 | 0.2928802 | 0.2772824 | 0.3288862 | 0.0274355 | Field |
| 7 | 0.0487341 | 0.0575530 | 0.2968365 | 0.2714732 | 0.2822194 | 0.0249371 | Field |
| 8 | 0.0525025 | 0.0605231 | 0.2847422 | 0.3107604 | 0.3060171 | 0.0266639 | None |
| 9 | 0.0486886 | 0.0608749 | 0.2702111 | 0.3516191 | 0.3198408 | 0.0257179 | None |
| 10 | 0.0530409 | 0.0614243 | 0.2819455 | 0.2387595 | 0.2751304 | 0.0272819 | Amplitude |
| 11 | 0.0530154 | 0.0599670 | 0.2913511 | 0.3083231 | 0.3044048 | 0.0276098 | Amplitude, Field |
| 12 | 0.0502905 | 0.0560388 | 0.2607333 | 0.3579644 | 0.3600537 | 0.0258797 | None |

A-STATUS counts the 5 regimes failing at least two ceilings. The number with any breach is 8. The controls demonstrate discrimination against these implementations. No live frontier-agent trial was run.

## Contract audit

The fixed crop, sample clock, coordinate origin, row order, nonperiodic patch support, FFT normalization and signs, line-shape units, spline boundary and evaluation grid, member order, positive reference, gain convention and uncertainty scale are explicit. There are no temporal causality windows, ranking ties or hidden rounding decisions. Equal weights and repeated conditions are permitted. Patch, regime and suite aggregation have separate definitions. Public file checks and hashes are in PUBLIC-HANDOFF.md.
