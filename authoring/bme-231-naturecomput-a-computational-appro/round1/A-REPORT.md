# Role A engineering report · Round 1

## Scope and physical evidence

This remains a single offline T05_CSB whole-cortex inference and perturbation problem. The two-file API, four returned fields, state channels, step size, compbio-gpu ARM64 image and CPU-only limits are unchanged. I read the complete previous B report before editing. The prior B and C reports and Harbor record refer to Round 0. Historical Role A material is retained, including the earlier controls under round0. The current verifier adapts the archived isolation and integrity harness. The new phantom, physics and scoring require independent Role B review.

The 384 virtual subjects each contribute 68 regions, three consecutive 80 ms calibration epochs and two 300 ms connected trajectories. Pairs of detectors observe different, sometimes nearly singular mixtures of the same two sources. A hidden fifth spatial field changes source sensitivity. The unknown gain acts before spatial leakage, the sensor after leakage, and the colored drift and contamination after the sensor. A remount changes the footprint in mid-epoch. Even a fully missing detector epoch still changes the biological state.

The tissue retains a fraction of adaptation and the full available, active and depleted resource pools at boundaries. Old rates determine release. Limited availability reduces local excitation and scales the outgoing rate at emission. Lagged tracts therefore transmit a history of rates and availability. A new stimulus alters the next response through both depletion and adaptation. Connected replay reconstructs the conditioning train from the submitted parameters before either arm. The conservation check is implicit in componentwise reconstruction of all E, I and W, with resources computed internally from the full history. No unobservable internal array or intermediate optimizer is graded. This is offline simulation and does not claim a streaming or clinical safety guarantee.

The upstream mapping and the new model assumptions are in PROVENANCE.md. The old blind generator sampled random graphs. The current tests load both 68-region numeric tables extracted from the pinned repository. crosscheck1.log reports exact table agreement, operator error below 8e-15 over 4096 states, conditioning log error below 5e-14 and sparse versus dense replay error below 3e-12. In three million resource updates no fraction left the simplex. An extra tick of delay, reversed weight orientation, deleted edges, resetting W, replenishing at reconnection and emitting unscaled E each broke consistency for all eight audit subjects.

## Reference and discrimination design

The reference fits five spatial fields and per-detector baseline variables. In whitened noise coordinates it differentiates each full train, propagating sensitivities through the epoch boundaries. Each pair contributes ten latent source variables and 24 baseline coefficients. The reference updates the paired robust normal equations with an atlas Schur complement, increasing prior precision during fitting. Only biological fields enter the dense delayed replay. The verifier uses independent scalar formulas vectorized across regions and sparse reduction of delayed emissions. Truth stays in the grader process. The worker imports only the staged submission, with instrumentation installed before importing network.

The asinh scales retain sensitivity to small fluctuations and compress large transient deviations. Each regime has five separate caps. In each column the pooled cap is strictly below the mean of the four regime caps. A pooled pass cannot excuse a failed regime. audit.py checks the numerical table against the grader, the public digests, kernel prefix, task metadata, syntax and anonymity. Smoke checks shapes, dtype and finiteness on a single two-region example.

* r0_winner contains the recovered two-file solver, including its conditional posterior quadrature and spatial estimation. Source edits are recorded in that directory. The archive replay matched the original trial on every recorded condition loss.
* r0_reconnected preserves the complete winning estimator and gives it the full new conditioning and connected forward path. It passed all 13 structural checks and failed all 25 accuracy ceilings. This isolates the cost of the wrong inverse model.
* strong_competent_baseline fits the full nonlinear train and paired detector model with unknown gain, outlier resistance, missingness, intercepts and slopes. It estimates local posterior means and variances, removes marginal prior precision and applies heteroscedastic spatial shrinkage. Its approximation drops joint posterior correlations during the spatial step. It runs the same complete replay as the reference.
* spatial_l2 fits the coupled spatial model with a moment-matched Gaussian approximation to the contamination mixture. It uses the true mixture variance 6.445.
* decoupled_or_static uses the supplied population centres and performs the entire conditioning and connected simulation.
* standalone_bypass exercises the full working algorithm with its own local step implementation. It passes smoke. The worker recorded zero calls to the provided operator in each stage and rejected it before scoring.
* nop leaves the two stubs untouched.

## Protocol

The exact Docker tag was bmebench-a-bme-231-naturecomput-a-computational-appro:r1. Each disposable container had two CPUs, all four requested thread variables set to two, network disabled, and a 3500 MiB cgroup. run1.sh installs one control or the reference in a fresh workspace, extracts the tests, runs smoke except for nop, and times the full verifier. archived1.sh restores the archived environment and tests in a disposable container to check the recovered source. The reported times exclude build and smoke. All raw measurements are in r1-logs.

Development calibration used 18941 and 617049. devpilot and fresh617049 were measurement runs with temporary unit cutoffs. Neither is a validation draw. freeze1.md and freeze1.sha256 record the final plan and task before the final runs. Development and repeat use 18941. Both held-out runs change only the main seed. No seed was discarded. The probes have fixed separate seeds. The results assess these workloads and controls. A fresh frontier-agent attempt and independent Role B verification are still outstanding.

## Docker results

| Run | Reward | Passed | Verifier seconds | Main worker seconds | Combined peak MiB | Regimes missing a ceiling |
|---|---:|---:|---:|---:|---:|---:|
| archived winner on Round 0 | 1.0 | 91/91 | 68.245 | 50.832 | 838.4 | — |
| dev | 1.0 | 38/38 | 35.237 | 30.089 | 1088.9 | 0 |
| repeat | 1.0 | 38/38 | 36.310 | 30.871 | 1088.4 | 0 |
| fresh84589317 | 1.0 | 38/38 | 35.343 | 30.192 | 1088.5 | 0 |
| fresh36739541 | 1.0 | 38/38 | 36.357 | 30.948 | 1088.6 | 0 |
| r0_winner | 0.0 | 10/38 | 106.460 | 87.875 | 1211.6 | 4 |
| r0_reconnected | 0.0 | 13/38 | 121.427 | 102.949 | 1211.3 | 4 |
| strong_competent_baseline | 0.0 | 16/38 | 35.611 | 29.913 | 1088.3 | 4 |
| spatial_l2 | 0.0 | 20/38 | 34.816 | 29.556 | 1088.7 | 4 |
| decoupled_or_static | 0.0 | 12/38 | 8.546 | 3.771 | 1087.4 | 4 |
| standalone_bypass | 0.0 | 4/13 | 32.619 | 31.051 | 1088.1 | — |
| nop | 0.0 | 4/13 | 1.631 | 0.300 | 505.9 | — |

A dash denotes an archived protocol or rejection before numerical scoring. The unchanged winner completed the new main worker and failed all 25 accuracy ceilings as well as reconstruction. The strong two-stage baseline passed every structural check and failed 17 of 20 individual regime ceilings and all five pooled ceilings.

### Pooled losses

| Run | Decay | Adaptation | Tonic | Population | Evoked |
|---|---:|---:|---:|---:|---:|
| dev | 0.594904 | 0.660111 | 0.590873 | 1.007955 | 1.296155 |
| repeat | 0.594904 | 0.660111 | 0.590873 | 1.007955 | 1.296155 |
| fresh84589317 | 0.584023 | 0.651111 | 0.579204 | 0.998321 | 1.262438 |
| fresh36739541 | 0.580075 | 0.650732 | 0.579073 | 0.999691 | 1.283819 |
| r0_winner | 1.949006 | 2.202821 | 1.884518 | 4.025898 | 3.234695 |
| r0_reconnected | 1.949006 | 2.202821 | 1.884518 | 2.873164 | 2.615541 |
| strong_competent_baseline | 0.879888 | 0.835931 | 0.820876 | 1.330038 | 1.563950 |
| spatial_l2 | 0.847062 | 0.880671 | 0.823763 | 1.295093 | 1.533832 |
| decoupled_or_static | 1.987566 | 1.976451 | 1.980862 | 2.821485 | 2.652851 |

### Every continuous ceiling

Entries give the observed loss and headroom percentage computed as 100 × (1 − observed / ceiling) before rounding. The repeat matched all 25 development values exactly.

| Draw and regime | Decay | Adaptation | Tonic | Population | Evoked |
|---|---:|---:|---:|---:|---:|
| dev · rest | 0.599091 (20.65%) | 0.626951 (19.93%) | 0.579008 (19.92%) | 1.110850 (20.37%) | 1.448375 (18.40%) |
| dev · adaptation | 0.586450 (18.77%) | 0.668213 (21.02%) | 0.564064 (18.84%) | 0.722690 (20.14%) | 0.868989 (19.54%) |
| dev · inhibitory | 0.608578 (19.39%) | 0.696985 (20.80%) | 0.631964 (19.29%) | 1.114354 (19.89%) | 1.382911 (18.41%) |
| dev · fast_excitation | 0.585498 (19.57%) | 0.648297 (18.14%) | 0.588456 (20.69%) | 1.083928 (19.11%) | 1.484347 (18.22%) |
| dev · pooled | 0.594904 (17.37%) | 0.660111 (18.00%) | 0.590873 (17.36%) | 1.007955 (17.72%) | 1.296155 (16.65%) |
| fresh84589317 · rest | 0.597907 (20.81%) | 0.620995 (20.69%) | 0.571699 (20.93%) | 1.104854 (20.80%) | 1.428358 (19.53%) |
| fresh84589317 · adaptation | 0.564316 (21.84%) | 0.666231 (21.25%) | 0.539206 (22.42%) | 0.719677 (20.48%) | 0.872558 (19.21%) |
| fresh84589317 · inhibitory | 0.602573 (20.19%) | 0.687685 (21.85%) | 0.611764 (21.87%) | 1.095354 (21.25%) | 1.294792 (23.61%) |
| fresh84589317 · fast_excitation | 0.571296 (21.53%) | 0.629533 (20.51%) | 0.594147 (19.93%) | 1.073398 (19.90%) | 1.454042 (19.89%) |
| fresh84589317 · pooled | 0.584023 (18.89%) | 0.651111 (19.12%) | 0.579204 (18.99%) | 0.998321 (18.50%) | 1.262438 (18.81%) |
| fresh36739541 · rest | 0.581728 (22.95%) | 0.627955 (19.80%) | 0.564123 (21.97%) | 1.117562 (19.89%) | 1.462065 (17.63%) |
| fresh36739541 · adaptation | 0.562766 (22.05%) | 0.651192 (23.03%) | 0.552365 (20.52%) | 0.717543 (20.71%) | 0.880419 (18.48%) |
| fresh36739541 · inhibitory | 0.605995 (19.74%) | 0.700701 (20.37%) | 0.625770 (20.08%) | 1.097582 (21.09%) | 1.301849 (23.19%) |
| fresh36739541 · fast_excitation | 0.569811 (21.73%) | 0.623082 (21.33%) | 0.574033 (22.64%) | 1.066078 (20.44%) | 1.490946 (17.85%) |
| fresh36739541 · pooled | 0.580075 (19.43%) | 0.650732 (19.16%) | 0.579073 (19.01%) | 0.999691 (18.39%) | 1.283819 (17.44%) |

Observed headroom spans 16.65% to 23.61%. The slowest complete oracle verification had 16.50× headroom. The slowest main worker had 17.45× headroom.

Build the stated image from the environment directory. Run archived1.sh for the archived replay and run1.sh with the Round 1 run names as arguments. Run summary1.py to verify the logs, the recorded winning metrics and the frozen task digests, then audit.py for the solver-facing checks.
