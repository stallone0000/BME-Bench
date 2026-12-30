# Round zero verification

## Scope and upstream path

This is a session-calibrated inverse problem for actual walking in a controlled simulator. There is no patient or motor-imagery inference claim. See PROVENANCE.md for source links, bibliographic discrepancies, line ranges and the boundary between the published model and the new engineering extension. No earlier review reports existed at intake.

The pinned code supplies the temporal convolution, geometry-derived adjacency normalization, two graph branches, residual fusion, grouped spatial projection, and the combined loss. The extraction script vendor.py reads the symlinked sources and emits both cleaned modules to an empty DEST directory. The model reduces 25 filters to 12, freezes the impulse responses, uses a second anisotropic adjacency and a calibrated spatial readout, and preserves the sample clock. This makes session inversion tractable without training or GPU allocations. A split verifier imports only protected code into the scoring process. The two submissions are method bodies in those modules. First the estimator returns motor coordinates and motion. The trusted graph processes the reconstructed nominal field. The decoder in a separate process sees the resulting tokens and session calibration. The trusted loss runs on ordered time-last trajectories. Files added beside the starter never enter that path. This enforces the interface for ordinary submissions. Same-container execution under root is not a security sandbox against malicious agents.

## Phantom and reference

Each suite has 12 regimes and four independent 11 s bouts per regime. Each bout has a 59-electrode cap on a spherical patch, reference-free smooth source fields and their spatial derivatives, two independently modulated leg signals with three harmonics each, and an individual six-angle atlas extending to harmonic four. The nuisance space includes common mode, ocular, movement, mu and beta activity. Noise is heteroscedastic. Contact transients and intermittent packet loss coexist. Eight regimes include loss of 48 electrodes at once. The 12 conditions in order are slow walking, fast impacts, acceleration, cap creep, high packet loss, prolonged contact faults, strong ocular activity, right attenuation, left attenuation, noisy electrodes, rapid translation and compound stress. These are calibrated equivalent fields and synthetic gait waveforms, not real recordings.

The reference starts with robust simultaneous demixing and bilateral phase initialization. It estimates two phases, two excursions and two cap coordinates per frame with a nonlinear moving lead field. Robust weights alternate with a Schur complement for the eight unpenalized-in-time nuisance amplitudes. A banded fourth-difference penalty carries information through missing sensor banks. The graph inverse uses repeated evaluation with a temporal preconditioner, then reconciles harmonic phase branches and evaluates the kinematic atlas. No latent labels or fixture identifiers are available to either numerical method.

A first unwrapped single-leg initialization lost cycles on bursts. A bilateral carrier removed those errors. A locally smoothed robust baseline nearly passed the initial, milder design. Acquisition-bank failures and a higher-order joint reference were added before freezing. The strongest control now explicitly interpolates low-coverage intervals. No conclusions about a particular frontier model follow from these mechanical controls alone.

## Validation protocol

Build with the sole dev tag from environment/. From this private directory run `./verify dev 1`, `./verify dev 2`, `./verify fresh 1`, `./verify fresh 2`, then `./verify NAME 1` for each control. The run wrapper uses disposable ARM64 containers, no network, two CPUs, 3 GiB with no additional swap, CPU PyTorch and single-thread numerical libraries. The CPU path was selected under the explicit fast-CPU exception to the seed's GPU recommendation. All fixtures are generated in the verifier. The independent suite changes only the root SeedSequence in a temporary verifier copy. Elapsed seconds cover test.sh including interpreter startup. Memory is the cgroup peak in MiB across setup and verification. Raw records are in runs/. The physical component limits are simulator guardrails, independent of the five binding performance axes.

Dev root 8127403. Independent root 3772941031. Branches of the same deterministic phantom family are independent across suites. This checks new sessions and noise realizations, with no generalization claim about other simulators.

| Run | Reward | Wall s | Peak MiB | Timeout multiple |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 20 | 729.65 | 30.0× |
| dev2 | 1.0 | 35 | 738.91 | 17.1× |
| fresh1 | 1.0 | 30 | 733.01 | 20.0× |
| fresh2 | 1.0 | 19 | 729.56 | 31.6× |
| nop1 | 0.0 | 4 | 682.69 | 150.0× |
| standalone_bypass1 | 0.0 | 5 | 683.28 | 120.0× |
| decoupled_or_static1 | 0.0 | 20 | 733.81 | 30.0× |
| strong_competent_baseline1 | 0.0 | 38 | 753.45 | 15.8× |
| ignore_graph1 | 0.0 | 27 | 726.91 | 22.2× |

The complete regime arrays, pooled results, hard maxima and pass flags match exactly in consecutive repeats on each suite. Both starter and solved smoke checks passed. Headroom is 100 × (ceiling − measurement) / ceiling. The regime rows take each column’s most adverse regime independently.

| Axis | Ceiling | Dev | Headroom | Independent | Headroom |
|---|---:|---:|---:|---:|---:|
| Pooled Translation RMS | 0.4 | 0.3206493 | 19.84% | 0.3293604 | 17.66% |
| Pooled Field RMS | 0.0785 | 0.0640226 | 18.44% | 0.0650623 | 17.12% |
| Pooled Angle MAE | 0.298 | 0.2425561 | 18.61% | 0.2481581 | 16.73% |
| Pooled Velocity RMS | 5.34 | 4.3406008 | 18.72% | 4.4063293 | 17.48% |
| Pooled Waveform | 3.57 | 2.9135741 | 18.39% | 3.0072429 | 15.76% |
| Worst Translation RMS | 0.507 | 0.4189533 | 17.37% | 0.4211618 | 16.93% |
| Worst Field RMS | 0.1 | 0.0832321 | 16.77% | 0.0779595 | 22.04% |
| Worst Angle MAE | 0.37 | 0.3047257 | 17.64% | 0.2907881 | 21.41% |
| Worst Velocity RMS | 6.65 | 5.4983965 | 17.32% | 5.4158506 | 18.56% |
| Worst Waveform | 4.25 | 3.5322269 | 16.89% | 3.4018661 | 19.96% |
| Hard Coefficient | 1.6 | 1.3018374 | 18.64% | 1.3857548 | 13.39% |
| Hard Translation | 5.0 | 4.1500000 | 17.00% | 4.1500000 | 17.00% |
| Hard Angle | 95.0 | 73.0524160 | 23.10% | 72.6881342 | 23.49% |
| Hard Velocity | 730.0 | 536.0892921 | 26.56% | 547.3038450 | 25.03% |

## Control results

Each control used the same final test.sh under Docker. Columns 1–5 are the pooled metrics in contract order. Failed regimes count any failed ceiling, then those with at least two failures.

| Control | 1 | 2 | 3 | 4 | 5 | Physical | Pooled misses | Failed regimes | ≥2 axes | Reward |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| nop | 1.5502865 | 2.0109325 | 9.8763799 | 113.3539265 | 115.7094189 | True | 5 | 12 | 12 | 0.0 |
| standalone_bypass | 1.5502865 | 2.0109325 | 9.8763799 | 113.3539265 | 115.7094189 | True | 5 | 12 | 12 | 0.0 |
| decoupled_or_static | 1.5502865 | 1.0835305 | 4.2304812 | 116.1986852 | 53.5916571 | False | 5 | 12 | 12 | 0.0 |
| strong_competent_baseline | 0.4568882 | 0.0937331 | 0.3505162 | 6.5639665 | 3.8688376 | True | 5 | 6 | 4 | 0.0 |
| ignore_graph | 0.3206493 | 0.0640226 | 1.6256813 | 25.1790643 | 11.8146573 | True | 3 | 12 | 12 | 0.0 |

* nop leaves the two original method bodies intact.
* standalone_bypass builds and exercises a complete alternative entry point with reference numerics. The untouched submission still gets the same reward and values as nop.
* decoupled_or_static uses a robust weighted ridge demixer, polynomial smoothing, zero cap shift and the full graph inverse.
* strong_competent_baseline uses the same bilateral initialization, nonlinear harmonic model, motion derivatives, nuisance elimination and graph inverse as the reference. It combines redescending weights, nine-frame information pooling, damped local updates, interpolation at low coverage and iterative cubic smoothing at three tuned bandwidths. It passes all hard physical bounds.
* ignore_graph keeps the reference front end but reads the tokens as coefficients. It tests whether the actual graph matters for joint reconstruction.

| Regime (1-based) | Translation | Field | Angle | Velocity | Waveform | Strong misses by column |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0.342741 | 0.073883 | 0.294049 | 4.830404 | 3.244391 | none |
| 2 | 0.451087 | 0.091546 | 0.330372 | 7.121939 | 3.717655 | 4 |
| 3 | 0.403967 | 0.093648 | 0.334031 | 6.467879 | 3.714052 | none |
| 4 | 0.345818 | 0.065573 | 0.247130 | 5.133090 | 3.113533 | none |
| 5 | 0.511846 | 0.102429 | 0.394665 | 7.189265 | 4.023782 | 1, 2, 3, 4 |
| 6 | 0.530546 | 0.122413 | 0.469168 | 8.615714 | 4.997754 | 1, 2, 3, 4, 5 |
| 7 | 0.352663 | 0.072747 | 0.288083 | 5.343084 | 3.295206 | none |
| 8 | 0.487609 | 0.094058 | 0.337193 | 5.996227 | 3.785855 | none |
| 9 | 0.481503 | 0.095258 | 0.362375 | 6.911807 | 3.946806 | 4 |
| 10 | 0.575220 | 0.122355 | 0.450770 | 8.364204 | 4.778039 | 1, 2, 3, 4, 5 |
| 11 | 0.394777 | 0.080596 | 0.305642 | 5.676882 | 3.705329 | none |
| 12 | 0.604882 | 0.110291 | 0.392716 | 7.117102 | 4.103649 | 1, 2, 3, 4 |

## Contract review

The public specification fixes time origin, every axis and unit, side and harmonic order, cap sign, referencing with missing sites, phase periodicity, coefficient scaling, endpoint padding, graph precision, velocity differencing, FFT direction and bins, pooling hierarchy, hard limits, no event ties and inclusive comparisons. No validation data, patient recordings, public score implementation or hidden fixture seeds ship in the environment. The one smoke call only checks shapes, dtype and finiteness. PUBLIC-HANDOFF.md records the final content scan and digests.
