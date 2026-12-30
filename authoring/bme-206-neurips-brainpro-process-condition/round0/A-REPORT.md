# Round 0 engineering and discrimination report

## Scope and fit

CPU-only T01_BSP. The supplied ARM64 neuro-signal base has PyTorch, einops, SciPy, NumPy and threadpoolctl. No install, CUDA access, checkpoint, patient record, network call, or training run is needed. The manuscript's full training setup would exceed the budget. This task directly extends its masked reconstruction subsystem. See PROVENANCE.md for the commit and line mapping. The institutional CBCR notice was copied verbatim. Use and redistribution under that license are non-commercial.

Each case is a ten-second, 200 Hz research phantom. A hemispherical cap approximation and softened dipole fields produce four shared and four protocol-selected spatial modes. Innovations excite frequency-varying damped rhythms with changing power. Every regime combines gain drift, reference drift and mains pickup, varying packet masks, noise and intermittent faults. The projected cap changes between trials. Each of 12 regimes has 36 independent clips. The exact fixed designs are in tests/phantom.py. Three cues cross three contact-failure families (decaying pops, partial attenuation and inter-input bridging), with additional variation in which cap regions lose coverage, reference amplitude, readout variance, motion of the gains and spectral width. An absent lead has no target. A lost packet on a retained lead does.

## Executed upstream path

* The real template, family grouping and align_eeg map every retained row to an electrode and region. The shared and active banks are selected in the same protocol order as in training. The released SpatialLearner runs on electrode basis inputs with its last activations temporarily set to identity. Its fine and region-mean responses define the calibrated synthesis map used to generate the voltages. Its ordinary nonlinear forward runs again on prediction and truth for the feature metric.
* The released patchify, apply_maks and unpatchify functions implement packet erasure. The training window and channel weighting are retained. The released region-aware loss with sharpness eight measures every retained sample. Ground truth for the separate projections replaces a training-time separation penalty. There is no learned encoder, margin training, or claim of reproducing downstream accuracies.
* The grader loads only hash-verified upstream code into its scoring process. A separate interpreter receives calibration and masked measurements, runs the two required methods and returns arrays. The estimated map enters the actual inverse and is checked independently. The scorer projects modes using its own trusted map. Neither a standalone file nor a precomputed tensor is an entry point. Process separation limits accidental leakage. It is not an adversarial security boundary against a root process.
* The oracle uses a constrained joint gain fit with two ensemble equalities, a banded nonstationary temporal precision including the unknown common reference, and iterative contact reliability from line-suppressed initialization and whole-packet energy and increment residuals. Restoring the total alone can hide branch mixing. Excess temporal smoothing can degrade increments and regional feature recovery. The five losses measure those competing effects.

## Contract and independent checks

The public contract fixes frame boundaries, clock, prehistory and terminal conditions, noise placement, gain gauge, order, IDs, region zero, nonlinear evaluation, exact scoring reductions, inclusive comparisons, units and amplitude guards. There is no ranking, matching or causal truncation. The only smoke fixture is a four-frame schema test. Independent checks in audit.py compare masks, spatial adjoints and perturbed losses against direct calculations, check exact zero at truth and reject malformed, nonfinite or out-of-range outputs across all 12 regimes. The reference is deterministic in double precision.

## Calibration history

An 18-window pilot passed but its independent worst feature margin dropped to 7.0%. Increasing every regime to 26 windows reduces sensitivity to a single clip. With separate regime cutoffs the harder branch varied across calibration suites. The final protocol uses one common per-branch voltage ceiling for the maximum over the 24 branch-by-regime scores. Both must pass separately in every regime. Five independent pooled ceilings remain. With 26 trials the second holdout had 29.82% headroom on its worst feature score. The final trial count is 36 per regime, with tighter limits on combined, shared, and spatial losses and on worst branch voltage. The oracle, signal generator and fault families were held fixed across these adjustments. Earlier pilot logs are diagnostic only.

## Final Docker verification

Built `bmebench-a-bme-206-neurips-brainpro-process-condition:dev` from the authorized ARM64 image. The final image digest is recorded in build.log. The private verify.sh runner uses --rm, two CPUs, all four thread variables set to two, no network and a 3 GiB container limit. The inverse temporarily limits its small BLAS operations to one thread. The grade runs via /tests/test.sh and writes /logs/verifier/reward.txt. The 580 s internal stop precedes the Harbor 600 s timeout. Direct Docker runs were used for these gates.

The development seed is 34911. The fresh holdout seed is 2065988988. It reruns the full suite, including fresh calibration, masks, currents, faults and gains. Only the seed assignment changes in a private bind-mounted driver. Each pair of runs has identical reported regime and pooled metrics, extrema and reward. The two independent batches are reported separately. No passing threshold is computed from the candidate. Times and peak memory are measured for each run.

| Suite | Rewards | Wall s | Cgroup peak MiB | Max map error | Max absolute µV | Timeout factor |
| --- | --- | --- | --- | --- | --- | --- |
| dev | 1.0 / 1.0 | 71 / 77 | 662.2 / 662.5 | 4.44e-16 | 179.59604 | 7.8× |
| 2065988988 | 1.0 / 1.0 | 64 / 80 | 662.9 / 663.0 | 4.44e-16 | 181.93374 | 7.5× |

The five binding continuous axes use percent headroom = 100 × (ceiling − error) / ceiling. Worst-case ceilings additionally protect individual regimes. The same branch ceiling applies to each branch individually. Exact map agreement (1e−10 absolute), finite float64 shapes and the 1000 µV bound are hard validity checks. All 432 windows per run passed all validity checks.

| Axis | Ceiling | Development | Independent holdout |
| --- | ---: | ---: | ---: |
| Combined pooled | 1.38 | 1.131270319 (18.02%) | 1.122776249 (18.64%) |
| Shared pooled | 1.11 | 0.892523218 (19.59%) | 0.910416839 (17.98%) |
| Selected pooled | 1.19 | 0.976213204 (17.97%) | 0.963231520 (19.06%) |
| Increment pooled | 0.86 | 0.701652620 (18.41%) | 0.697584520 (18.89%) |
| Features pooled | 0.099 | 0.080943499 (18.24%) | 0.079543639 (19.65%) |
| Combined worst | 1.79 | 1.497505659 (16.34%) | 1.427858431 (20.23%) |
| Either branch worst | 1.395 | 1.168818982 (16.21%) | 1.144341370 (17.97%) |
| Increment worst | 0.98 | 0.821969586 (16.13%) | 0.773518328 (21.07%) |
| Features worst | 0.129 | 0.109044360 (15.47%) | 0.098549093 (23.61%) |

## Negative controls

The no-op returns the untouched image. The bypass independently runs a noise-weighted pseudoinverse with smoothing, producing an 8×80 demonstration while leaving both required methods untouched. Both encounter the starter exception. The static solver fits a noise-weighted per-frame inverse with free reference and ridge stabilization. The strong baseline uses the entire second-order temporal prior, time-dependent availability, a latent reference, a 22-step standardized Huber IRLS fit, constrained two-coefficient gain recalibration and a final full-window solve. The additional control replaces scalar Huber with whole-packet group Huber. All three numerical controls pass the same exact adjoint and shape checks. Only their reconstruction errors cause rejection.

In the following table the metric order is combined, shared, selected, increment, features. Counts require at least two violated regime ceilings in the same regime.

| Control | Reward | Pooled vector or stop | Pooled misses | Regimes with ≥2 misses | Wall s |
| --- | ---: | --- | ---: | ---: | ---: |
| nop | 0.0 | Unimplemented adjoint | — | — | 6 |
| standalone_bypass | 0.0 | Unimplemented adjoint | — | — | 4 |
| decoupled_or_static | 0.0 | 6.998511479, 7.034522454, 7.270733011, 4.322811845, 0.430164797 | 5 | 12 | 20 |
| strong_competent_baseline | 0.0 | 3.202612139, 2.727329073, 2.735049954, 1.147155067, 0.218601140 | 5 | 12 | 101 |
| block_huber | 0.0 | 2.937188152, 2.486483184, 2.507409329, 1.068817419, 0.201330900 | 5 | 11 | 100 |

| Regime | Reference on development | Strong baseline on development | Failed axes |
| --- | --- | --- | --- |
| 1 | 0.819945628, 0.625199311, 0.723318650, 0.589278829, 0.057636368 | 1.830975761, 1.491557676, 1.634156674, 0.782257236, 0.123958740 | Combined, Shared, Selected |
| 2 | 1.029519440, 1.027192967, 0.964789911, 0.709853035, 0.079344434 | 3.603071954, 3.578908040, 3.201307330, 1.282169772, 0.256847048 | Combined, Shared, Selected, Increment, Features |
| 3 | 1.497505659, 0.968569343, 1.168818982, 0.821969586, 0.109044360 | 3.761547746, 2.875281120, 2.963587472, 1.337251776, 0.252973608 | Combined, Shared, Selected, Increment, Features |
| 4 | 1.184668665, 0.823694768, 1.006131783, 0.686920989, 0.087209624 | 3.357367972, 2.518738197, 2.825339851, 1.230251983, 0.237933329 | Combined, Shared, Selected, Increment, Features |
| 5 | 0.862905528, 0.949606414, 0.910293796, 0.680470900, 0.061806937 | 1.724683885, 1.938109125, 1.800773825, 0.855130416, 0.121328585 | Shared, Selected |
| 6 | 1.354781566, 0.959579453, 1.022332809, 0.692067731, 0.091545246 | 4.640188224, 3.788511451, 3.829569606, 1.265989557, 0.288248227 | Combined, Shared, Selected, Increment, Features |
| 7 | 1.009182056, 0.768085412, 0.880863879, 0.691241053, 0.071584793 | 4.101730284, 3.169935290, 3.378133261, 1.396369195, 0.289275297 | Combined, Shared, Selected, Increment, Features |
| 8 | 1.045789588, 1.004213082, 1.049615865, 0.711606478, 0.078206817 | 2.895818042, 2.901181096, 2.764102006, 1.204189579, 0.212057077 | Combined, Shared, Selected, Increment, Features |
| 9 | 1.111824416, 0.840165154, 0.915335421, 0.678973577, 0.075424090 | 2.225363419, 1.870353500, 1.977084076, 0.850543288, 0.141748521 | Combined, Shared, Selected, Features |
| 10 | 1.236197861, 0.918718833, 1.082459699, 0.768893587, 0.088468000 | 2.118175166, 1.689296452, 1.917162587, 0.905574498, 0.144121840 | Combined, Shared, Selected, Features |
| 11 | 0.711641374, 0.751171232, 0.725840748, 0.579026923, 0.051752070 | 2.876619471, 2.770812941, 2.532152632, 1.150700573, 0.210831532 | Combined, Shared, Selected, Increment, Features |
| 12 | 1.419912249, 0.980535029, 1.147014255, 0.771680290, 0.099365710 | 3.727633375, 3.001915923, 3.020784932, 1.277666268, 0.244384249 | Combined, Shared, Selected, Increment, Features |

Full per-regime logs including the individual branch extrema are in gates/. This is a mechanical gate against implemented numerical controls. It does not measure a blind frontier-agent pass rate.
