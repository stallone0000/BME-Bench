# Role A engineering report

## Scope and fit

This is a new T01_BSP task. No prior B or C report existed. The paper, release commit, license and section-to-code crosswalk are documented in PROVENANCE.md. The release contains real PyTorch inference operators. This benchmark uses short PSG calibration waveforms, not a training run. The sleep application and model geometry come from the paper. The two-track telemetry limit, hidden source and hardware dynamics, noise phantoms and fidelity objectives are benchmark extensions. There are no patient records, diagnostic claims or stochastic learning steps.

A one-second EEG bank contains alpha, slow-wave and spindle motifs. EOG contains quiet, paired excursion and rolling-eye potentials. EMG includes suppressed activity, sustained tone and a burst. Samples use 100 Hz and the physical amplitude scales in the contract. Each of twelve regimes has 176 independent records of 42 packets with a pre-roll. The suite has 88,704 scored packet times. A semi-Markov microstate, asynchronous electrode delays, cross-talk, variable gain, changing lead contacts and missing channels interact with full spatiotemporal covariance. Regimes cover frontal blinks, ocular drift, tremor, reference slip, slow contact loss, clock wander, jaw cross-talk, shared motion, low EEG gain, ocular detachment, muscle lead fade and mixed arousal.

## Critical execution path

For all 729 ordered edges per regime the verifier calls the vendored EEGEncoder convolution blocks, expert lifts, projection into the mean-curvature manifold, two layers of two-head directed attention, HypLayerNorm, intrinsic pooling, HypLinear and the released LorentzMLR. These are fixed reproducible probes. The training pipeline and heavy dependencies are absent. Calibration is checked independently, including intrinsic descent for the final center. The validated attention, latent vectors and logits directly enter scoring. No alternate executable interface is accepted. The pristine syntax outside the three repair bodies is checked before a separate worker invokes the model.

The oracle whitens only present sensor coordinates. It contracts the quadratic response of two adjacent motifs with packet gains and integrates the contact, duration and source chain in both time directions. The replay stage evaluates paired paths on a reduced state lattice. It retains both matchings of neighboring unordered pairs, with waveform, missing-lead, event and nonlinear risk terms in one path objective. This is a constrained approximation, with no global optimality claim. The verifier independently constructs a sparse 80-state environmental process and computes conditional edge means. A third check in a-controls/direct_check.py explicitly synthesizes all 729 waveforms and sums two-packet hypotheses in four regimes. Maximum absolute disagreement with both inference implementations was below 1.1e−14 (results/direct.log).

## Calibration and reproducibility

Ceilings were set from development seed 45902 before independent seed 718933. The second suite retains the calibrated physical profiles but redraws records, states, dwells, gains, missingness and Gaussian noise independently. The contract fixes all clock origins, packet edges, mask semantics, pre-roll and terminal behavior. No uniquely preferred tie resolution is required. The sole public fixture checks shapes, dtype and range. The final image was built with ./build, then tested with ./trial and the control names below. The final ARM64 image digest is in results/image.log. Its public smoke passed after the oracle patch. The wrapper runs offline as root with two CPUs, two math threads per library, and a 3 GiB cgroup limit including swap. GPU count is zero because deterministic CPU inference fits. Full logs are in results/.

| Clean run | Reward | All checks | Seconds including startup | Peak GiB | Timeout factor |
|---|---:|---:|---:|---:|---:|
| oracle_dev2 | 1.0 | 12/12 | 50 | 1.266 | 12.00× |
| oracle_dev3 | 1.0 | 12/12 | 53 | 1.267 | 11.32× |
| oracle_fresh2 | 1.0 | 12/12 | 50 | 1.269 | 12.00× |
| oracle_fresh3 | 1.0 | 12/12 | 51 | 1.267 | 11.76× |

Within each pair all 72 regime values were identical at printed full precision. The discrete conditions passed on every run, including int64 range, two tracks with pre-roll, the immutable scaffold, finite bank outputs, positive sheet, self-exclusion and stochastic rows. Calibration agreement and manifold tolerances are hard correctness checks. No partial credit is available. Continuous headroom below is 100 × (ceiling − measured loss) / ceiling. Worst is the maximum over regimes on that axis.

| Axis and lock | Limit | Dev loss | Dev margin | Fresh loss | Fresh margin |
|---|---:|---:|---:|---:|---:|
| wave pooled | 0.205 | 0.16575227 | 19.15% | 0.16510937 | 19.46% |
| gap pooled | 0.0336 | 0.02717361 | 19.13% | 0.02724667 | 18.91% |
| change pooled | 0.0185 | 0.01494063 | 19.24% | 0.01500387 | 18.90% |
| routing pooled | 0.0485 | 0.03910130 | 19.38% | 0.03892545 | 19.74% |
| latent pooled | 0.0353 | 0.02850788 | 19.24% | 0.02841235 | 19.51% |
| readout pooled | 0.0309 | 0.02492618 | 19.33% | 0.02482208 | 19.67% |
| wave worst | 0.26 | 0.20967346 | 19.36% | 0.21013255 | 19.18% |
| gap worst | 0.0452 | 0.03654852 | 19.14% | 0.03632785 | 19.63% |
| change worst | 0.024 | 0.01934355 | 19.40% | 0.01942540 | 19.06% |
| routing worst | 0.0662 | 0.05330568 | 19.48% | 0.05305193 | 19.86% |
| latent worst | 0.0446 | 0.03599032 | 19.30% | 0.03614659 | 18.95% |
| readout worst | 0.0384 | 0.03096894 | 19.35% | 0.03077322 | 19.86% |

## Wrong controls

The untouched and standalone cases fail at the required model entry point. The standalone file performs full probabilistic recovery and waveform-pair quantization outside the upstream class. A separate invocation verified its output shape and code range (results/standalone_format.log). Two single-operator ablations retain the rest of the reference and restore one released approximation each. Both are rejected by the independent calibration test.

The static control integrates the full packet covariance and all delays while replacing the physiological and hardware dynamics with stationary averages. The strong control fits maximum-likelihood separable sensor and temporal covariance factors by alternating conditional updates for every hardware state, then uses the full duration, contact and code smoother and the joint path optimizer. This is a standard structured covariance approximation. A second numerical control uses the exact nonseparable posterior and exhaustively minimizes waveform and gap risk over all pairs at each tick, then chooses the best warm-up and track matching for nonlinear risk.

| Control | Reward | Pooled axes over | Regimes over | Regimes over on ≥2 axes | Seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | 8 | 0.791 |
| standalone_bypass | 0.0 | — | — | — | 6 | 0.791 |
| chordal_score | 0.0 | — | — | — | 8 | 1.200 |
| ambient_pool | 0.0 | — | — | — | 6 | 1.201 |
| decoupled_or_static | 0.0 | 5 | 9 | 8 | 47 | 1.234 |
| strong_competent_baseline | 0.0 | 6 | 12 | 12 | 53 | 1.277 |
| full_covariance_local | 0.0 | 3 | 8 | 5 | 43 | 1.267 |

| Numerical control, pooled | Wave | Gap | Change | Routing | Latent | Readout |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.1784088 | 0.0442152 | 0.0188257 | 0.0592686 | 0.0459038 | 0.0413160 |
| strong_competent_baseline | 0.3131199 | 0.1607457 | 0.0778812 | 0.3084522 | 0.2264847 | 0.2127243 |
| full_covariance_local | 0.1593230 | 0.0244024 | 0.0254029 | 0.0435479 | 0.0388805 | 0.0360463 |

The following counts use individual regime ceilings in regime order 0 through 11.

* decoupled_or_static exceeded 0, 4, 1, 2, 3, 0, 0, 4, 4, 2, 4, 2 axes.
* strong_competent_baseline exceeded 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6 axes.
* full_covariance_local exceeded 0, 1, 2, 0, 3, 1, 0, 3, 1, 2, 3, 0 axes.

The full-covariance local control achieves lower pooled waveform and gap losses than the oracle. Its change, latent and readout losses exceed their pooled ceilings. This verifies a real cost to optimizing just the signal reconstruction.

These tests establish deterministic numerical discrimination. No live frontier-agent trial was performed. The physiological signals are synthetic, and generalization was tested on independent recordings under the specified calibrations. No extension to patient performance is implied.
