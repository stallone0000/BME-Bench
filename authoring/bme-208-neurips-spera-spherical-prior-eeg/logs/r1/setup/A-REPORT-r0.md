# Role A engineering report

## Fit and scope

The upstream implementation has an offline checkpoint-free path. This task keeps the actual inference code on CPU in the ARM64 neuro-signal image. The paper’s target-encoder computation is adapted to a signal restoration instrument. We use a small, deterministically initialized four-block probe with nonzero angular terms, including the tabulated pair coefficients. This measures fidelity under a fixed nonlinear transform. It does not validate learned features, downstream clinical performance or the paper's pretraining results. See PROVENANCE.md for the citation, code map and distribution notice.

The verifier generates 12 groups of 10 independent four-second recordings. The groups vary montages, loss of local electrodes, dominant rhythms, ocular propagation strength, lead noise and the dynamics of unflagged contact faults. Source gains change every 80 ms. Wiring changes every fourth gate, including across second boundaries. The second acquisition bank loses its offset marker in every gate. It samples only six of sixteen ticks. The per-gate fault affects the shared electrode before differencing. Pulse-like ocular envelopes excite two nuisance processes. No human data or external weights enter the task.

## Execution and validation

The spatial calibration method must deliver the complete standardized forward field from the supplied module. The encoder extension predicts a distribution of full fields, timing probabilities and contact probabilities. The packaged worker runs under a separate UID inside the root-launched verifier. Inputs cross a binary pipe and only fixed-size numeric predictions return after shape checks. The grader checks immutable prefixes, imports the upstream core from those verified bytes, and computes the clean and predicted features itself. It checks the geometric field against an independent forward call. It then scores voltage, masked latent L1, spectral relation KL, per-bin empirical CRPS and two calibrated sensor diagnostics. Averaging features and relations after the nonlinear measurements makes a point estimate risky. Finite values, reference, amplitude, probability normalization, shapes and all quantitative locks are conjunctive. No timing score.

The oracle computes per-gate Gaussian evidence for the joint offset and contact hypotheses using a conditional covariance of the burst given the long bank. It marginalizes both labels for reporting. For the waveform path it fixes the most likely offset, then the most likely contact conditional on that offset. A block-banded precision system spans the entire recording, propagates both quadratures and resets only the contact at each gate. Triangular solves yield 24 antithetic conditional draws. A common scale limits any isolated excursion at each time while preserving the spatial mean. The gate decisions approximate full-record discrete inference, so the waveform ensemble omits uncertainty over alternate wiring fault and timing hypotheses.

Private validate.py compares the fast evidence with direct dense Gaussian evaluation of every hypothesis and the two-gate conditional mean with dense Gaussian conditioning. Maximum absolute errors were 5.26e-14 and 1.04e-13 or less. Forward hooks recorded coordinate embedding, pair bias, anchor features and blocks 0 through 3. The test recording produced 36 selected tokens with 48 latent dimensions and 45 spectral bins each. The public smoke test passed under the oracle. See logs/operators.

## Development history

The first synchronous version failed discrimination. A classical solver approached the reference on all physical and representation scores. Adding bank timing uncertainty, contact probabilities and colored temporal evidence exposed errors even when the smoothed voltage looked plausible. A second implementation using diagonal cosine-domain mode covariances still passed a prototype using only quadratic probability losses. The final grading uses logarithmic loss across the suite and bounded root Brier scores per regime. A development stress draw reached 15.045 before range protection. That recording passed after the common scaling fix. Development and stress suites use disjoint random streams. No solver reads the seed, generator, labels or group identity.

The primary margin check is the six pooled scores plus the largest regime score per column for the development and independent stress runs. We also retained every ceiling for the additional replication. All its pooled margins stayed in the requested range. Its worst voltage, latent and clock errors were lower, giving those three regime ceilings 25–28% headroom. All exact percentages follow. We left the limits frozen for this extra check.

## Oracle gates

The development seed is 740925. The independent stress seed is 376194829. After freezing the solver and verifying generalization, we calibrated the sensor ceilings to cover both sets with fair margins. A third seed, 421991, was reserved for an additional post-calibration replication. Only the SEED line differs. Each run starts from the pristine image and installs the solution again. All values are minimized. Percentages give (limit − measured) / limit × 100. Worst means the largest regime score on that axis. Diagnostic pooled scores are log losses in nats and the regime scores are root Brier errors.

| Pooled | Limit | Dev | Stress | Additional replication |
|---|---|---|---|---|
| Voltage | 0.5 | 0.402576 (19.48%) | 0.397896 (20.42%) | 0.399077 (20.18%) |
| Latent | 0.335 | 0.269621 (19.52%) | 0.266889 (20.33%) | 0.264965 (20.91%) |
| Relation | 0.246 | 0.199682 (18.83%) | 0.193770 (21.23%) | 0.197405 (19.75%) |
| Power | 0.7 | 0.564200 (19.40%) | 0.557799 (20.31%) | 0.557786 (20.32%) |
| Clock | 0.202 | 0.159399 (21.09%) | 0.165864 (17.89%) | 0.161388 (20.10%) |
| Contact | 0.7 | 0.545868 (22.02%) | 0.587850 (16.02%) | 0.539501 (22.93%) |

| Worst | Limit | Dev | Stress | Additional replication |
|---|---|---|---|---|
| Voltage | 0.61 | 0.494509 (18.93%) | 0.483719 (20.70%) | 0.443656 (27.27%) |
| Latent | 0.412 | 0.330505 (19.78%) | 0.313353 (23.94%) | 0.303019 (26.45%) |
| Relation | 0.296 | 0.227131 (23.27%) | 0.230458 (22.14%) | 0.250838 (15.26%) |
| Power | 0.761 | 0.610793 (19.74%) | 0.605346 (20.45%) | 0.599699 (21.20%) |
| Clock | 0.51 | 0.401647 (21.25%) | 0.425626 (16.54%) | 0.378281 (25.83%) |
| Contact | 0.822 | 0.654164 (20.42%) | 0.689816 (16.08%) | 0.644736 (21.56%) |

All six oracle runs passed field agreement, finite values, ensemble size, dimensions, common reference, voltage range and probability gates. Those discrete gates admit zero violations. Each pair reproduced all 12 regime rows, aggregates and exceedance counts exactly.

| Run | Reward | Elapsed seconds | 600 s / elapsed | Cgroup peak MiB |
|---|---|---|---|---|
| dev1 | 1.0 | 54 | 11.11× | 696.0 |
| dev2 | 1.0 | 57 | 10.53× | 693.1 |
| fresh1 | 1.0 | 53 | 11.32× | 695.6 |
| fresh2 | 1.0 | 58 | 10.34× | 693.7 |
| holdout1 | 1.0 | 54 | 11.11× | 696.7 |
| holdout2 | 1.0 | 56 | 10.71× | 696.2 |

## Controls

The untouched and standalone controls fail before scoring because the packaged spatial extension remains unimplemented. The bypass contains an independent polynomial field implementation and a stand-alone static reconstruction. The in-package static estimator uses mean onset, prior incident noise covariance and a minimum-MSE spatial inverse. The strong control evaluates all start/contact combinations with a Gaussian spatial model and colored contact covariance, includes the full first-bank and overlap correction, then performs full temporal smoothing and 24 posterior draws. The additional frequency control also accounts for mode-specific temporal variances in a finite cosine basis. It drops off-diagonal temporal covariance during hypothesis selection. Both use the same full trajectory solver as the oracle once decisions have been made.

| Control | Reward | Missed pooled ceilings | Regimes failing ≥2 axes | Seconds |
|---|---|---|---|---|
| nop | 0.0 | Field gate | N/A | 4 |
| standalone_bypass | 0.0 | Field gate | N/A | 4 |
| decoupled_or_static | 0.0 | Voltage, Latent, Relation, Power, Clock, Contact | 12 | 8 |
| strong_competent_baseline | 0.0 | Clock, Contact | 6 | 21 |
| frequency | 0.0 | Clock | 0 | 21 |

| Control statistic | Voltage | Latent | Relation | Power | Clock | Contact |
|---|---|---|---|---|---|---|
| decoupled_or_static pooled | 0.831328 | 0.554006 | 1.066432 | 1.532345 | 2.397895 | 2.107835 |
| decoupled_or_static worst | 0.910686 | 0.602639 | 1.507969 | 1.635407 | 0.953463 | 0.939601 |
| decoupled_or_static exceeded | 12 | 12 | 12 | 12 | 12 | 12 |
| strong_competent_baseline pooled | 0.476758 | 0.310814 | 0.216494 | 0.609510 | 0.640875 | 2.944054 |
| strong_competent_baseline worst | 0.571944 | 0.363353 | 0.253692 | 0.653646 | 0.603437 | 0.984373 |
| strong_competent_baseline exceeded | 0 | 0 | 0 | 0 | 7 | 11 |
| frequency pooled | 0.418970 | 0.277732 | 0.202990 | 0.573606 | 0.233351 | 0.661948 |
| frequency worst | 0.514947 | 0.337583 | 0.236674 | 0.618812 | 0.459531 | 0.696989 |
| frequency exceeded | 0 | 0 | 0 | 0 | 0 | 0 |

Strong baseline double failures in zero-based regimes 1, 3, 7, 8, 9, 10. The additional frequency approximation fails on the pooled suite. Exact unrounded readings and the full per-regime matrix are in logs/final-*.

| Regime | Wiring | Band | Sites / leads | Dev clock | Dev contact | Strong clock | Strong contact |
|---|---|---|---|---|---|---|---|
| 0 | chain | alpha | 20 / 7 | 0.282828 | 0.627616 | 0.501455 | 0.974796 |
| 1 | tree | mu | 18 / 6 | 0.327955 | 0.367058 | 0.595187 | 0.908368 |
| 2 | star | slow | 22 / 8 | 0.202795 | 0.555377 | 0.431383 | 0.893120 |
| 3 | chain | beta | 21 / 6 | 0.366075 | 0.625099 | 0.600468 | 0.934313 |
| 4 | tree | slow | 19 / 7 | 0.125677 | 0.636259 | 0.417351 | 0.984373 |
| 5 | local | alpha | 24 / 8 | 0.132443 | 0.462260 | 0.416369 | 0.936263 |
| 6 | star | mu | 22 / 6 | 0.401647 | 0.310194 | 0.592205 | 0.774126 |
| 7 | local | beta | 20 / 8 | 0.285077 | 0.430138 | 0.559118 | 0.885709 |
| 8 | chain | mu | 18 / 6 | 0.361556 | 0.654164 | 0.590729 | 0.937175 |
| 9 | local | slow | 23 / 7 | 0.274106 | 0.420626 | 0.603437 | 0.924775 |
| 10 | tree | alpha | 24 / 6 | 0.291259 | 0.553326 | 0.540088 | 0.924481 |
| 11 | star | beta | 21 / 8 | 0.176679 | 0.409055 | 0.445874 | 0.876258 |

## Reproduction and scope

The host ran ARM64 Docker with the authorized shared base and the exact requested development tag. All manual runs used auto-removal, no networking, 2 CPUs, all four thread environment variables at 2, and a 3 GiB cgroup limit. No GPU was exposed. The worker is unprivileged, while the image retains the default root user and capabilities. The 600-second timeout applies to the complete verifier. No Harbor agent session or independent frontier model trial was run. These controls demonstrate discrimination against the specified implementations only.

Build the environment directory under the tag in build.log. From this authoring directory, run `./run.sh oracle local`, `./run.sh oracle stress "$PWD/unseen"` and `./run.sh oracle replication "$PWD/holdout"`. For the controls substitute any name in the table for oracle, using distinct log names. The private installer reuses the spatial and encoder integration code for numerical controls. The public manifest is in PUBLIC-HANDOFF.md. The named notice and license in UPSTREAM-LICENSE.txt must accompany every distributed copy outside the blind runtime.
