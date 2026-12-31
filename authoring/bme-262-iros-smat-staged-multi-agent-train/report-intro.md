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
