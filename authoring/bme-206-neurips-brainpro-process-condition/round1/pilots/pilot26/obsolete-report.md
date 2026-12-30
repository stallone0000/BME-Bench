# Round 0 engineering and discrimination report

## Scope and fit

CPU-only T01_BSP. The supplied ARM64 neuro-signal base has PyTorch, einops, SciPy, NumPy and threadpoolctl. No install, CUDA access, checkpoint, patient record, network call, or training run is needed. The manuscript's full training setup would exceed the budget. This task directly extends its masked reconstruction subsystem. See PROVENANCE.md for the commit and line mapping. The institutional CBCR notice was copied verbatim. Use and redistribution under that license are non-commercial.

Each case is a ten-second, 200 Hz research phantom. A hemispherical cap approximation and softened dipole fields produce four shared and four protocol-selected spatial modes. Innovations excite frequency-varying damped rhythms with changing power. Every regime combines gain drift, reference drift and mains pickup, varying packet masks, noise and intermittent faults. The projected cap changes between trials. Each of 12 regimes has 26 independent clips. The exact fixed designs are in tests/phantom.py. Three cues cross three contact-failure families (decaying pops, partial attenuation and inter-input bridging), with additional variation in which cap regions lose coverage, reference amplitude, readout variance, motion of the gains and spectral width. An absent lead has no target. A lost packet on a retained lead does.

## Executed upstream path

* The real template, family grouping and align_eeg map every retained row to an electrode and region. The shared and active banks are selected in the same protocol order as in training. The released SpatialLearner runs on electrode basis inputs with its last activations temporarily set to identity. Its fine and region-mean responses define the calibrated synthesis map used to generate the voltages. Its ordinary nonlinear forward runs again on prediction and truth for the feature metric.
* The released patchify, apply_maks and unpatchify functions implement packet erasure. The training window and channel weighting are retained. The released region-aware loss with sharpness eight measures every retained sample. Ground truth for the separate projections replaces a training-time separation penalty. There is no learned encoder, margin training, or claim of reproducing downstream accuracies.
* The grader loads only hash-verified upstream code into its scoring process. A separate interpreter receives calibration and masked measurements, runs the two required methods and returns arrays. The estimated map enters the actual inverse and is checked independently. The scorer projects modes using its own trusted map. Neither a standalone file nor a precomputed tensor is an entry point. Process separation limits accidental leakage. It is not an adversarial security boundary against a root process.
* The oracle uses a constrained joint gain fit with two ensemble equalities, a banded nonstationary temporal precision including the unknown common reference, and iterative contact reliability from line-suppressed initialization and whole-packet energy and increment residuals. Restoring the total alone can hide branch mixing. Excess temporal smoothing can degrade increments and regional feature recovery. The five losses measure those competing effects.

## Contract and independent checks

The public contract fixes frame boundaries, clock, prehistory and terminal conditions, noise placement, gain gauge, order, IDs, region zero, nonlinear evaluation, exact scoring reductions, inclusive comparisons, units and amplitude guards. There is no ranking, matching or causal truncation. The only smoke fixture is a four-frame schema test. Independent checks in audit.py compare masks, spatial adjoints and perturbed losses against direct calculations, check exact zero at truth and reject malformed, nonfinite or out-of-range outputs across all 12 regimes. The reference is deterministic in double precision.

## Calibration history

An 18-window pilot passed but its independent worst feature margin dropped to 7.0%. Increasing every regime to 26 windows reduces sensitivity to a single clip. With separate regime cutoffs the harder branch varied across calibration suites. The final protocol uses one common per-branch voltage ceiling for the maximum over the 24 branch-by-regime scores. Both must pass separately in every regime. Five independent pooled ceilings remain. The oracle, signal generator and fault families were held fixed across these adjustments. Earlier pilot logs are diagnostic only.

## Final Docker verification

Built `bmebench-a-bme-206-neurips-brainpro-process-condition:dev` from the authorized ARM64 image. The final image digest is recorded in build.log. The private verify.sh runner uses --rm, two CPUs, all four thread variables set to two, no network and a 3 GiB container limit. The inverse temporarily limits its small BLAS operations to one thread. The grade runs via /tests/test.sh and writes /logs/verifier/reward.txt. The 580 s internal stop precedes the Harbor 600 s timeout. Direct Docker runs were used for these gates.

The development seed is 34911. Fresh holdout seeds are 1889936109 and 1747798898. Each reruns the full suite, including fresh calibration, masks, currents, faults and gains. Only the seed assignment changes in a private bind-mounted driver. Each pair of runs has identical reported regime and pooled metrics, extrema and reward. The two independent batches are reported separately. No passing threshold is computed from the candidate. Times and peak memory are measured for each run.

| Suite | Rewards | Wall s | Cgroup peak MiB | Max map error | Max absolute µV | Timeout factor |
| --- | --- | --- | --- | --- | --- | --- |
| dev | 1.0 / 1.0 | 56 / 65 | 665.7 / 664.3 | 4.44e-16 | 172.14751 | 9.2× |
| 1889936109 | 1.0 / 1.0 | 53 / 65 | 660.1 / 663.8 | 4.44e-16 | 162.53346 | 9.2× |
| 1747798898 | 1.0 / 1.0 | 66 / 53 | 661.8 / 662.2 | 4.44e-16 | 182.28670 | 9.1× |

The five binding continuous axes use percent headroom = 100 × (ceiling − error) / ceiling. Worst-case ceilings additionally protect individual regimes. The same branch ceiling applies to each branch individually. Exact map agreement (1e−10 absolute), finite float64 shapes and the 1000 µV bound are hard validity checks. All 312 windows per run passed all validity checks.

| Axis | Ceiling | Development | Holdout 1 | Holdout 2 |
| --- | ---: | ---: | ---: | ---: |
| Combined pooled | 1.4 | 1.135699918 (18.88%) | 1.082703674 (22.66%) | 1.105145836 (21.06%) |
| Shared pooled | 1.125 | 0.905222121 (19.54%) | 0.875960270 (22.14%) | 0.876030300 (22.13%) |
| Selected pooled | 1.19 | 0.971617729 (18.35%) | 0.932573857 (21.63%) | 0.944265122 (20.65%) |
| Increment pooled | 0.86 | 0.700985629 (18.49%) | 0.688338104 (19.96%) | 0.692931643 (19.43%) |
| Features pooled | 0.101 | 0.081660004 (19.15%) | 0.077184975 (23.58%) | 0.077883844 (22.89%) |
| Combined worst | 1.83 | 1.492007729 (18.47%) | 1.347585093 (26.36%) | 1.349175126 (26.27%) |
| Either branch worst | 1.41 | 1.149857523 (18.45%) | 1.066497770 (24.36%) | 1.077902388 (23.55%) |
| Increment worst | 0.98 | 0.817017416 (16.63%) | 0.756000891 (22.86%) | 0.784170676 (19.98%) |
| Features worst | 0.132 | 0.110261098 (16.47%) | 0.098807989 (25.15%) | 0.092634550 (29.82%) |

## Negative controls

The no-op returns the untouched image. The bypass independently runs a noise-weighted pseudoinverse with smoothing, producing an 8×80 demonstration while leaving both required methods untouched. Both encounter the starter exception. The static solver fits a noise-weighted per-frame inverse with free reference and ridge stabilization. The strong baseline uses the entire second-order temporal prior, time-dependent availability, a latent reference, a 22-step standardized Huber IRLS fit, constrained two-coefficient gain recalibration and a final full-window solve. The additional control replaces scalar Huber with whole-packet group Huber. All three numerical controls pass the same exact adjoint and shape checks. Only their reconstruction errors cause rejection.

In the following table the metric order is combined, shared, selected, increment, features. Counts require at least two violated regime ceilings in the same regime.

| Control | Reward | Pooled vector or stop | Pooled misses | Regimes with ≥2 misses | Wall s |
| --- | ---: | --- | ---: | ---: | ---: |
| nop | 0.0 | Unimplemented adjoint | — | — | 5 |
| standalone_bypass | 0.0 | Unimplemented adjoint | — | — | 4 |
| decoupled_or_static | 0.0 | 7.010833741, 7.084704224, 7.301298873, 4.345857326, 0.429894884 | 5 | 12 | 17 |
| strong_competent_baseline | 0.0 | 3.202765444, 2.746089747, 2.739261117, 1.149775831, 0.219207344 | 5 | 12 | 84 |
| block_huber | 0.0 | 2.937515426, 2.502951704, 2.507578552, 1.070785025, 0.201972976 | 5 | 11 | 71 |

| Regime | Reference on development | Strong baseline on development | Failed axes |
| --- | --- | --- | --- |
| 1 | 0.838490259, 0.633426622, 0.735295487, 0.590810643, 0.058433011 | 1.864452906, 1.533485569, 1.650712091, 0.785785057, 0.126240793 | Combined, Shared, Selected |
| 2 | 1.046644296, 1.030377613, 0.965535055, 0.711280664, 0.081004117 | 3.624341119, 3.575058165, 3.211019190, 1.263767215, 0.255624433 | Combined, Shared, Selected, Increment, Features |
| 3 | 1.492007729, 0.942967189, 1.149857523, 0.817017416, 0.110261098 | 3.759645774, 2.792945521, 2.930268387, 1.344128215, 0.255448908 | Combined, Shared, Selected, Increment, Features |
| 4 | 1.169579791, 0.827940339, 1.010949558, 0.685974732, 0.086458240 | 3.304128789, 2.532267284, 2.822989947, 1.224763664, 0.234228346 | Combined, Shared, Selected, Increment, Features |
| 5 | 0.862915482, 0.944373018, 0.907196832, 0.680090726, 0.061756514 | 1.711043173, 1.896133601, 1.766085629, 0.852364465, 0.119048711 | Shared, Selected |
| 6 | 1.436098232, 1.019439639, 1.083391069, 0.713391216, 0.097618689 | 4.619025650, 3.842897921, 3.931310724, 1.290047622, 0.286374671 | Combined, Shared, Selected, Increment, Features |
| 7 | 1.022417624, 0.776493414, 0.878766852, 0.697948104, 0.073831614 | 4.101145654, 3.173467367, 3.333627608, 1.406214346, 0.295480485 | Combined, Shared, Selected, Increment, Features |
| 8 | 1.062505118, 1.032915815, 1.060516814, 0.716196989, 0.079078159 | 2.902671281, 2.994741444, 2.811804906, 1.218260620, 0.210290471 | Combined, Shared, Selected, Increment, Features |
| 9 | 1.123590672, 0.847859301, 0.912640132, 0.681134790, 0.076480405 | 2.258356789, 1.890242495, 1.975957122, 0.853648943, 0.143260064 | Combined, Shared, Selected, Features |
| 10 | 1.209251117, 0.931582444, 1.059717861, 0.766655547, 0.087276144 | 2.080616856, 1.690278578, 1.880569244, 0.902498602, 0.142946437 | Combined, Shared, Selected, Features |
| 11 | 0.717170310, 0.761120924, 0.729009789, 0.581245873, 0.052527164 | 2.876365546, 2.800570504, 2.547429933, 1.153328207, 0.211421661 | Combined, Shared, Selected, Increment, Features |
| 12 | 1.365614806, 1.014186595, 1.063176742, 0.736506513, 0.095595171 | 3.770630944, 3.077458950, 2.987883714, 1.271530245, 0.248705792 | Combined, Shared, Selected, Increment, Features |

Full per-regime logs including the individual branch extrema are in gates/. This is a mechanical gate against implemented numerical controls. It does not measure a blind frontier-agent pass rate.
