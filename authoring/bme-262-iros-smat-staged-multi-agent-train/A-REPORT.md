# Role A verification, Round 1

## Scope

The task is a single CPU deployment problem. I read the full previous B report before editing. The B and C reports and statuses here describe Round 0. The public handoff lists the new agent-visible files. See PROVENANCE.md for the source map, license and distribution notices.

I verified the pinned upstream revision b147cf20c1e3541a7786a5aa0304e125c213575e and compared the bilateral reference with both hip channels of the segmented stride. They agree exactly. On 1,000 sequential observations the frozen CPU actor agreed with the released stage-four hardware actor within 2.981e−7 maximum absolute output error. See ground.py and checks/r1/ground.log. The actor, its two past inputs, three past outputs, mirrored inference, 10,818 weights and 100 bilateral samples are unchanged.

The passive fit, 6 Nm pilot and delayed 10 or 15 Nm stage share a coupled sagittal plant. The stage-four actor advances on both true and estimated anatomical states. Motor commands affect body response, cuff deformation and muscle unloading. The new posture, wearable inertial readings, recruitment envelopes, effort targets and disturbance processes are synthetic benchmark extensions. This evaluates simulated deployment only. No participant measurements, retraining or clinical validation are implied.

## Why the old approach fails

The archived winner fits the passive gait with splines, identifies the strap, adapts an impedance model and plans through the motor queue with a projected quadratic fit. It attributes changes of anatomical center to encoder slip and aims for full effort. The new trials allow independent neutral-posture shifts and cuff re-seating. Effective effort changes over unannounced transitions. The bilateral activation proxy mixes both limbs, is filtered and is suppressed by the torque actually delivered. The full nominal bound still applies. Tracking the effort-scaled actor competes with velocity alignment, the effort-scaled saturation penalty, braking protection and request variation. Estimation errors also change the nominal command and the admissible request interval.

The reference profiles the strap pole, fits the inertial channels and uses pilot excitation to separate recruitment, cross-talk and unloading. It tracks gait, changing posture, posture rate, migration and compliance together. It checks joint inertial innovations for attachment artifacts, tracks effort and its slope in activation space and forecasts actor and body responses over the queue. No trial labels, disturbance timing, seeds or future observations are used.

## Adversarial verification

The assessor retains the plant, true state, latent effort and both independent actors in the parent. A child process receives individual frame calls over a synchronous socket. Requests are returned before the next simulation step. Only numeric data cross back. The worker checks read-only inputs. The harness checks frozen assets, actor parity, sensitivity, replay, divergent futures, boundary bursts, hard bounds and resource use.

The hidden suite exercises cadence reversals, high lag, severe telemetry corruption, asymmetric mechanics, fast saturation and slow braking. Each has two presets and three independent realizations per preset. Every single trial faces all five ceilings in addition to the five pooled ceilings.

* recover.py reconstructs the winner from the archived immutable prefix, the final source listing at item 48 and its overlapping terminal tail at item 54. It checks the original 19,836-byte file size.
* The upgraded baseline extends that file with inertial calibration, robust moving-center tracking, calibrated encoder fallback, bilateral envelope regression, online unloading correction and smoothed effort targets in the projected motor optimizer.
* The static controller fits both encoders and straps during calibration, carries the fixed fit forward and bounds nominal commands. The standalone control produces a bounded periodic gait and torque without using observations for phase. The untouched starter is the no-op.

## Reproduction

Build the environment as `bmebench-a-bme-262-iros-smat-staged-multi-agent-train:r1`. From this directory run `./check.sh replay r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop oracle1 oracle2 fresh1 fresh2`, then `python3 audit.py` and `python3 report.py`. Each container has two CPUs, four numerical thread limits of two, no network, automatic removal and a 3 GiB cgroup limit. See checks/r1/ for JSON, rewards and wall times. The fresh grader differs only by the suite seed. The independent envelopes.py audit covers all 72 trajectories, including the order of transition times, bounds on posture, slip, compliance and effort, and telemetry loss. Calibration used 680241 and 91830277. A subsequent stress run on 74310629 passed but exposed slow recovery from an inertial artifact. I improved the paired residual gate and reserved 45199712 for independent final evaluation. I added a third realization to each preset in both suites to reduce sensitivity of the maximum braking loss to any one draw. All 24 original cases in each suite remain, with the same controller. The final change to the braking ceiling tightened it from 0.00580 to 0.00571. The held-out cases were unseen by the controller developer until after the algorithm was frozen. The sample count and final ceiling were selected after inspecting margins. See checks/r1/oracle24 and fresh24 for the initial results.

## Docker results

The unchanged winning file has SHA-256 `2a0e51d02f93170d593d59ae578c7449e2f51ac5dfa6edd03efb6432e1b467ad`. Its archive replay passed 25/25 in 7.882 s. The 60 individual measurements agree exactly with the Harbor result. The same file was copied whole for the Round 1 run.

| Run | Reward | Checks passed | Regimes with failures | Wall s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| oracle1 | 1.0 | 49/49 | 0/6 | 102.112 | 74.26 |
| oracle2 | 1.0 | 49/49 | 0/6 | 74.466 | 73.74 |
| fresh1 | 1.0 | 49/49 | 0/6 | 106.017 | 74.11 |
| fresh2 | 1.0 | 49/49 | 0/6 | 95.506 | 74.37 |
| r0_winner | 0.0 | 8/49 | 6/6 | 93.778 | 136.91 |
| strong_competent_baseline | 0.0 | 12/49 | 6/6 | 93.902 | 136.39 |
| decoupled_or_static | 0.0 | 8/49 | 6/6 | 21.265 | 73.93 |
| standalone_bypass | 0.0 | 8/49 | 6/6 | 20.177 | 74.33 |
| nop | 0.0 | 4/49 | 6/6 | 1.65 | 74.02 |

Slowest oracle used 106.017 s, giving 5.28× headroom against the inner timeout. RSS sums both process peaks. All 180 continuous measurements repeated exactly within each suite.

### Control measurements

| Control | Failed trials | Anatomy | Fidelity | Braking | Assistance | Variation |
|---|---:|---:|---:|---:|---:|---:|
| r0_winner | 36/36 | 0.1412590 | 0.2905513 | 0.0328998 | 0.0809081 | 0.0867019 |
| strong_competent_baseline | 36/36 | 0.0203431 | 0.1079268 | 0.0036659 | 0.0060005 | 0.0673276 |
| decoupled_or_static | 36/36 | 0.0545911 | 0.3603285 | 0.0670360 | 0.0997324 | 0.1007493 |
| standalone_bypass | 36/36 | 0.4013430 | 0.5268397 | 0.2618658 | 0.0601568 | 0.0422880 |
| nop | 36/36 | — | — | — | — | — |

The table gives pooled measurements. The winning and upgraded controllers completed all trials, passed all eight structural checks and incurred no hard violations. Failed regimes below count any individual loss above its ceiling.

* **r0_winner** failed biomechanical_asymmetry_interlimb_shift, cadence_reversal_compliance_drift, fast_gait_saturation_smoothness, high_lag_oscillatory_modulation, severe_glitches_and_dropouts, slow_gait_braking_combined_stress.
* **strong_competent_baseline** failed biomechanical_asymmetry_interlimb_shift, cadence_reversal_compliance_drift, fast_gait_saturation_smoothness, high_lag_oscillatory_modulation, severe_glitches_and_dropouts, slow_gait_braking_combined_stress.

### Binding continuous limits

The individual limit is checked on each trial in every regime. The rows below give the maximum across all 36 trials separately for each loss. Headroom equals 100 × (1 − measured / ceiling). Comparisons use full precision.

| Lock | Loss | Ceiling | Dev | Margin | Held out | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | anatomical_error | 0.0096 | 0.00769261 | 19.87% | 0.00780845 | 18.66% |
| Pooled | actor_fidelity | 0.123 | 0.09826391 | 20.11% | 0.09808989 | 20.25% |
| Pooled | braking_power_reserve | 0.00476 | 0.00387932 | 18.50% | 0.00374885 | 21.24% |
| Pooled | regularized_assistance_loss | 0.00605 | 0.00489408 | 19.11% | 0.00477269 | 21.11% |
| Pooled | request_variation | 0.079 | 0.06332096 | 19.85% | 0.06338185 | 19.77% |
| Worst trial | anatomical_error | 0.01125 | 0.00908619 | 19.23% | 0.00903369 | 19.70% |
| Worst trial | actor_fidelity | 0.143 | 0.11250728 | 21.32% | 0.11591521 | 18.94% |
| Worst trial | braking_power_reserve | 0.00571 | 0.00480810 | 15.80% | 0.00437199 | 23.43% |
| Worst trial | regularized_assistance_loss | 0.00855 | 0.00686824 | 19.67% | 0.00679873 | 20.48% |
| Worst trial | request_variation | 0.0915 | 0.07195315 | 21.36% | 0.07225212 | 21.04% |
