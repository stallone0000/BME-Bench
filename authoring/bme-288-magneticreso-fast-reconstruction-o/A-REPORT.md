# Round 2 Role A verification

## Scope and rationale

This is a single offline GRE calibration task on the imaging-gpu stack. A persistent CPU worker receives only the calibration scan. The hidden scanner keeps the acquired and clean k-space and applies a single submitted bank. The original geometry, batched complex gather and matrix multiply, Cartesian scatter, sensitivity encoding and CG remain on the scoring path. The engine and worker are byte-identical to the archive. The editable voxel response now uses the actual acquisition time of each tap. PROVENANCE.md records the upstream revision and distinguishes synthetic scanner extensions from the manuscript. These are controlled software experiments on synthetic slices with no clinical validation.

I read the full prior B report before editing. B and C reports in this directory describe Round 1. The prior grader and workload were the starting point for this Role A scanner. Round 2 still requires independent Role B review.

The Round 1 winner shared sparse spatial information across bipolar navigator echoes and estimated a free magnetization per pilot location. It fit a multiscale scout prior and a covariance-aware bank. Three changes break the physical assumptions behind that strategy while keeping the original call signature and numerical return types.

* The apparent spatial frequency of the navigator includes a transient affine component. The pilot observes the imaging field without that component, but shares the unknown navigator polarity phase. Frequency wrapping, incomplete echoes and impulsive contamination affect the ability to separate them.
* Complementary encodes fold two positions onto each coil pilot measurement. Opposite fold signs at the second echo, local relaxation, gain drift and different masks mean that the packed row cannot be interpreted as a single site. Scanner electronics drift between shots but have a tracked common mode.
* Phase accrues throughout each readout. Noise has complex correlation both along the readout and across channels. The per-sample gain cap includes all cross terms and exact reuse of clipped taps. Shrinkage affects exterior ghosts, complex signal and fine detail differently. The five axes cover tissue field error, multicoil error, exterior reconstruction error, circular-gradient error and propagated noise. All five have a pooled limit strictly below the mean of their six regime limits. The numerical inequalities use unrounded values.

The oracle estimates a coarse field from same-polarity coherence, refines the ramp and field with robust phase residuals and shares curvature across shots while allowing affine jumps. It estimates magnetization and receiver response in the folded pilot, reconciles the two phase measurements and refits both pilot echoes with a shared magnetization. The local operator combines a spatial prior with a coherent scout prediction and regularizes against the full spatiotemporal covariance. The same bank serves all five criteria. There are no regime labels, seed lookups, hidden measurements or test imports in the solution.

## Calibration history and validation design

Two preliminary 84-scan holdouts scored 1.0 but had margins outside the requested band. The first ranged from 15.07% to 25.73% and the second from 12.77% to 25.16%. Both were retired into development. Their original logs are under r2/unstratified. The final design blocks acquisition severity and scanner hardware across runs. Each regime has sixteen independently simulated scans with balanced timing and noise ranges. Within a given protocol, validation draws new anatomy, pose, field variation, channel response, transient bias, polarity phase, pilot magnetization, mask and noise. The scanner array and nominal severity stratum are held fixed for comparability. Validation measures new patients and disturbances on the same panel of simulated scanners.

Development bases 28103490, 6175412, 122362080 and 267526001 were used for numerical calibration. The reference and all 35 limits were frozen before drawing the final validation base. The prevalidation manifest covers all thirteen task files. Only BASE changes in the temporary validation workload, including the order and the independent probe. No change to the shipped workload is required. Each repeat runs in a new container. Each worker separately repeats the first scan after all other requests.

## Frozen measurements

The final development base is 28103490 and the new validation base is 373121060. Headroom is 100 × (1 − error / upper limit). The margin band applies to the 35 continuous comparisons. Execution budgets and physical safety bounds are separate gates. Repeated scores are identical at full precision and the repeated scan has zero maximum field and coefficient differences.

| Run | Passed | Reward | Wall seconds | 540 s budget factor | Peak MiB | Min headroom | Max headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle_dev | 46 | 1.0 | 22.739 | 23.75× | 659.49 | 18.43% | 22.61% |
| oracle_dev2 | 46 | 1.0 | 23.042 | 23.44× | 659.93 | 18.43% | 22.61% |
| oracle_fresh | 46 | 1.0 | 22.568 | 23.93× | 661.99 | 17.09% | 22.67% |
| oracle_fresh2 | 46 | 1.0 | 22.785 | 23.70× | 659.32 | 17.09% | 22.67% |

| Population | Axis | Ceiling | Dev error | Dev headroom | Fresh error | Fresh headroom |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Field | 0.3412 | 0.278324 | 18.43% | 0.277275 | 18.74% |
| Pooled | Multicoil | 0.05756 | 0.046509 | 19.20% | 0.046720 | 18.83% |
| Pooled | Ghost | 0.03469 | 0.028196 | 18.72% | 0.027927 | 19.50% |
| Pooled | Detail | 0.08321 | 0.067205 | 19.23% | 0.067739 | 18.59% |
| Pooled | Noise gain | 0.6121 | 0.498593 | 18.54% | 0.502305 | 17.94% |
| Respiratory | Field | 0.3364 | 0.271296 | 19.35% | 0.261082 | 22.39% |
| Respiratory | Multicoil | 0.05394 | 0.042813 | 20.63% | 0.042254 | 21.67% |
| Respiratory | Ghost | 0.03415 | 0.027240 | 20.23% | 0.026742 | 21.69% |
| Respiratory | Detail | 0.08264 | 0.064758 | 21.64% | 0.066240 | 19.84% |
| Respiratory | Noise gain | 0.6638 | 0.531206 | 19.98% | 0.533537 | 19.62% |
| Reposition | Field | 0.3325 | 0.267525 | 19.54% | 0.268708 | 19.19% |
| Reposition | Multicoil | 0.05364 | 0.042313 | 21.12% | 0.041662 | 22.33% |
| Reposition | Ghost | 0.03291 | 0.025931 | 21.21% | 0.025869 | 21.39% |
| Reposition | Detail | 0.07995 | 0.061877 | 22.61% | 0.063096 | 21.08% |
| Reposition | Noise gain | 0.6556 | 0.521427 | 20.47% | 0.524320 | 20.02% |
| Susceptibility | Field | 0.3702 | 0.294776 | 20.37% | 0.301596 | 18.53% |
| Susceptibility | Multicoil | 0.0605 | 0.048087 | 20.52% | 0.048051 | 20.58% |
| Susceptibility | Ghost | 0.03595 | 0.028456 | 20.85% | 0.028285 | 21.32% |
| Susceptibility | Detail | 0.09206 | 0.072318 | 21.44% | 0.072617 | 21.12% |
| Susceptibility | Noise gain | 0.7283 | 0.582007 | 20.09% | 0.586648 | 19.45% |
| LateEcho | Field | 0.3129 | 0.246931 | 21.08% | 0.245172 | 21.65% |
| LateEcho | Multicoil | 0.07098 | 0.056387 | 20.56% | 0.056712 | 20.10% |
| LateEcho | Ghost | 0.04138 | 0.033118 | 19.97% | 0.031998 | 22.67% |
| LateEcho | Detail | 0.0931 | 0.074781 | 19.68% | 0.073894 | 20.63% |
| LateEcho | Noise gain | 0.664 | 0.524709 | 20.98% | 0.535561 | 19.34% |
| Coupling | Field | 0.3391 | 0.273071 | 19.47% | 0.271703 | 19.88% |
| Coupling | Multicoil | 0.04736 | 0.037626 | 20.55% | 0.039011 | 17.63% |
| Coupling | Ghost | 0.02825 | 0.022640 | 19.86% | 0.023401 | 17.16% |
| Coupling | Detail | 0.06765 | 0.053505 | 20.91% | 0.056087 | 17.09% |
| Coupling | Noise gain | 0.3943 | 0.314177 | 20.32% | 0.313979 | 20.37% |
| Intermittent | Field | 0.3994 | 0.316343 | 20.80% | 0.315386 | 21.03% |
| Intermittent | Multicoil | 0.06625 | 0.051825 | 21.77% | 0.052632 | 20.55% |
| Intermittent | Ghost | 0.0399 | 0.031791 | 20.32% | 0.031265 | 21.64% |
| Intermittent | Detail | 0.09444 | 0.075991 | 19.53% | 0.074500 | 21.11% |
| Intermittent | Noise gain | 0.6441 | 0.518034 | 19.57% | 0.519787 | 19.30% |

## Docker controls

All controls used the frozen development scan suite. Counts include a failed regime only if all scans in that regime completed and a numerical ceiling failed. The table shows pooled errors.

| Control | Reward | Passed | Failed regimes | Field | Multicoil | Ghost | Detail | Noise gain | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 11/46 | 6 | 4.936758 | 0.541966 | 0.278810 | 0.553206 | 0.639967 | 193.572 |
| strong_competent_baseline | 0.0 | 24/46 | 6 | 0.498288 | 0.065743 | 0.038857 | 0.081703 | 0.504545 | 18.003 |
| decoupled_or_static | 0.0 | 18/46 | 6 | 4.937540 | 0.523282 | 0.269301 | 0.510027 | 0.519627 | 18.059 |
| standalone_bypass | 0.0 | 45/46 | 0 | 0.278324 | 0.046509 | 0.028196 | 0.067205 | 0.498593 | 22.983 |
| nop | 0.0 | 6/46 | — | — | — | — | — | — | 0.186 |
| uncorrelated_readout | 0.0 | 45/46 | 0 | 0.278324 | 0.047633 | 0.029057 | 0.069847 | 0.525214 | 23.229 |
| low_ridge | 0.0 | 39/46 | 6 | 0.278324 | 0.047974 | 0.027796 | 0.063425 | 0.665419 | 23.773 |
| high_ridge | 0.0 | 25/46 | 6 | 0.278324 | 0.064424 | 0.042370 | 0.111044 | 0.364313 | 24.366 |

The archived Harbor trial ending in e48gVDx scored 1.0. The original agent event log contains fourteen successful workspace-edit commands. The recovery script extracts those edits in sequence. The replay helper rebuilds both modules from the archived starter and verifies byte equality. The checksums in r2/replay.log identify the actual files copied by the Docker harness. No adapter or parameter changes are applied. The winner completes the suite, the independent invocation probe, and the repeat. The calibration quality failures alone suffice to reject it.

The strong control estimates the odd-echo affine phase and spatial field per shot. It fits robust channel gains and two complex components per fold at both echoes, then estimates a transient affine bias using circular pilot residuals. It uses the same dwell and covariance-aware kernel design as the reference. It passes the worker, physical and integration gates. The decoupled control uses the navigator as the imaging field while retaining the folded pilot gain fit. The standalone control runs the complete reference algorithm from a different module and leaves the required calibration class untouched. All its numerical scores match the oracle. Only the integration probe rejects it. The no-op leaves both starter stubs untouched.

The extra controls retain the joint estimator. One omits only readout correlation. The other two change only the noise penalty by factors of 0.15 and 7. Lowering the penalty improves pooled detail but crosses all seven noise limits. Raising it reduces pooled noise but breaks signal, exterior and detail limits. Omitting readout correlation passes all 35 score comparisons but violates the individual sample cap.

| Control | Failed pooled metrics | Additional failed gates |
|---|---|---|
| r1_winner | field, multicoil, ghost, detail, noise_gain | physical_and_noise_bounds |
| strong_competent_baseline | field, multicoil, ghost | — |
| decoupled_or_static | field, multicoil, ghost, detail | — |
| standalone_bypass | — | calibrate_calls_estimate_and_matches |
| nop | — | calibrate_calls_estimate_and_matches, all_96_scans_completed, physical_and_noise_bounds, repeat_scan_determinism, worker_clean_eof_shutdown |
| uncorrelated_readout | — | physical_and_noise_bounds |
| low_ridge | noise_gain | — |
| high_ridge | multicoil, ghost, detail | — |


| Regime | Winner failed scores | Strong baseline failed scores |
|---|---|---|
| Respiratory | field, multicoil, ghost, detail, noise_gain | field, multicoil, ghost |
| Reposition | field, multicoil, ghost, detail, noise_gain | field, multicoil, ghost |
| Susceptibility | field, multicoil, ghost, detail | field, multicoil |
| LateEcho | field, multicoil, ghost, detail, noise_gain | field, multicoil, ghost, detail |
| Coupling | field, multicoil, ghost, detail, noise_gain | field, multicoil, ghost |
| Intermittent | field, multicoil, ghost, detail, noise_gain | field, multicoil, ghost, detail |

## Verification and reproducibility

The private audits cross-check all 96 scan geometries in each suite, masks, time ranges, gain gauge, sensitivity normalization and covariance definiteness. Representative scans from every family also undergo explicit Fourier simulation and an independent comparison against the stationary innovation filter. Additional checks cover the two pilot signs, navigator phase, dense normal equations, duplicate-tap cancellation and overload. An initial diagnostic required bitwise zero on a cancelling pair. The fresh run exposed floating-point roundoff in the direct covariance contraction. The final audit uses 1e−13 absolute tolerance for that zero-variance identity. The observed residual variances were zero and 3.33 × 10⁻¹⁶. No production score or threshold changed. PUBLIC-HANDOFF.md contains nine public hashes. task.sha256 covers all thirteen task files and matches the prevalidation snapshot. The public build contains a single noiseless shape check. All receipts and control implementations are outside the build context.

From the authoring directory, use `python3 -B r2/validate.py` for the archived verdicts or `r2/run_all` to rebuild and rerun. The harness uses the specified ARM64 image tag, two CPUs, four thread limits set to two, a 3 GiB cgroup, no network, automatic removal and a cleanup trap. The suite limit is measured through shutdown, inside the outer 600 second verifier budget. This is a numerical integration test with a process boundary. It does not isolate malicious root code. The Docker runs are local Role A evidence. Independent blind verification and a new solver trial are pending.
