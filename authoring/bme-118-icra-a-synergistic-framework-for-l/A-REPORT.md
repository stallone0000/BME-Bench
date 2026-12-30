# Role A commissioning report, Round 2

**bme-118-icra-a-synergistic-framework-for-l** · T09_BRB · physics-robotics · linux/arm64

## Evidence of the strategy change

I read the prior B report before editing. The live task matched the archived Round 1 sources. The Harbor trial ending in cgAwQbT preserved the command transcript and verifier output. I recovered the winning sources from completed items 13, 15, 34, 36, 48, 53 and 60, verified the intermediate listing against item 56, and installed all three modules verbatim from a-controls/r1_winner. This includes the last separate _optim.py. The archived Docker replay scored 1.0 and reproduced the 6,740-byte reference JSON after removing the shell log's trailing newline. SHA-256 is 324524da51685931b9ac8e185f360ccc0e1043108f464f2f7e5614e757f63ef4. See r2/original.json, replay1/run.log and restore.py.

The winner estimates play, gain and load, uses a settled posture target, and optimizes a single actuator increment with hot-zone clearance and exposure checks. The new queue commits the current interval’s motor motion before requesting the trim. A second relaxation stage separates the queued setpoint and motor encoders. Mount motion at nodes 10 and 20, viscoelastic relaxation and the resulting reaction all affect subsequent rod solves. The squared residual displacement drives irreversible work and supplies heat to two reservoirs. Heat exchange, separate accumulated exposures and axial sheath take-up close the mechanical feedback loop. Growing buffers make early errors consequential even after cooling. The new checks measure sleeve deflection and motor jerk alongside reconstruction, tracking, temperature and aiming. Each individual run and the tick-weighted pool must pass.

## Grounding and causal boundary

The two C++ physical kernels and the deployed weights match the pinned upstream repository byte for byte. See PROVENANCE.md. The clean parent hashes and rebuilds the rig, computes the learned prior, recomputes the learned drive against the reported estimate, integrates the loaded rod and measures both spheres against every closed segment. The added sleeve dynamics and heat indices are normalized phantom assumptions without clinical calibration.

A worker with UID 65534 receives only the current immutable packet over pipes. Future positions, loads, motion profiles, measurement noise and scenario identities stay in the parent. Each delivered target and zone is duplicated across compatibility slots. The parent checks the returned drive to 1e−10 mm. The integration check keeps the Round 1 repair for unchanged source files. Memory sampling can miss transients between packets. Python call tracing checks ordinary integration and is not a security boundary for arbitrary native code. The offline one-frame smoke check contains no hidden workloads. The refreshed public hashes and source scan are in PUBLIC-HANDOFF.md.

## Workloads and calibration history

The 14 runs contain 252 approach ticks and 874 scored ticks. Run lengths after approach are 54, 62, 58, 66, 72, 64, 54, 62, 62, 66, 72, 64, 64 and 54. The suite covers low response, broad play on reversals, axial oscillation, maximum payload, prolonged camera loss and depth sweeps. Runs 0, 1, 7, 9, 11, 12 and 13 reproduce high lag, high work and exposure, long strokes, loaded tracking, two difficult depth sweeps and high reconstruction error respectively. The other seven are independent draws spanning all six regimes. They change response, gain, fixture poses, camera noise, reference, sleeve mounts and protected geometry. Some physical parameters are fixed by regime, including maximum payload and reversal play. None of these profiles or seeds is available to the candidate.

Development exposed several failure modes. A fixed geometric guard without thermal memory was sufficient in the early one-way heat model. Thermal take-up now feeds the next solve. A five-update plan reduced tracking error and work compared with six updates on the development suite, motivating a fresh calibration of the actuation and scoring limits. The first five-update candidate failed a previously unseen depth sweep at validation root 533446587. Its 1.528 mm distal aiming RMS exceeded 0.97 mm. That case is now regression run 12. The final controller gives pointing a higher weight for all frames. The previous validation seeds became development data. With the revised planner, root 734946925 passed but left 13.03% on pooled tracking. I changed that ceiling from 0.430 to 0.442 mm, keeping the reference, dynamics and individual ceilings frozen. Root 326931355 passed but left 11.92% on worst-run reconstruction. I added its slow-servo trial as regression 13 and recalibrated the RMS limits to cover all observed stress cases. Root 871159132 passed, with a 24.77% reserve on pooled sleeve displacement. I tightened that limit from 0.666 to 0.650 mm without changing the plant or reference. Root 793921016 passed with 10.91% pooled aim reserve. The second sharp change in sweep depth (run 11) is now also a fixed regression. I set the pooled aiming ceiling to 0.484 mm with both sweeps present. A new sweep is still drawn at run 5. Fresh qualification uses a new draw after freezing. Earlier tuning logs in r2 are excluded from qualification.

## Reference and adversarial submissions

The oracle fits the independent calibration poses, propagates contact sensitivities and uses a joint covariance update for cable parameters and lateral force. A reduced loaded solve supplies derivatives. The estimate drives both the firmware and the two sleeve histories. Each tick the controller extrapolates only from recent packets, predicts spool travel, relaxation, contact and thermal expansion, and solves two bounded local quadratic models of a five-update plan. It commits only the first update.

The independent baseline uses nonlinear least-squares calibration and a filtered lateral-load fit, propagates play, queue, sleeve and thermal histories, and predicts a committed pose followed by two controllable poses. Its nonlinear finite-difference rollouts include both spheres, shear and aiming. Two bounded solves penalize speed, acceleration and jerk. It observes all installed limits. The static alternative uses nominal loaded geometry and a damped tip inverse. The standalone bypass computes an independent constant-curvature inverse outside the required hooks. Nop exercises the starter. Two matched ablations use a shortened three-update plan or a geometric guard without thermal feedback. Their physical failures are independent of source integration.

## Docker qualification

The tag was `bmebench-a-bme-118-icra-a-synergistic-framework-for-l:r2`. Image `sha256:6dd6c01dc1baccdd5f586aed837957c5c2c545701548767c1ef7e99f389a72e7 linux/arm64`. Every run used automatic removal, two CPUs, no network and a 3 GiB memory and swap cap. Elapsed seconds include solution installation, smoke, rig rebuild and verification. The slowest oracle took 87.421 s, leaving 6.41× against the 560 s alarm and 6.86× against the 600 s task timeout. Peak memory is container cgroup memory. Each pair of oracle results matched byte for byte. The tag was removed after verification. See r2/cleanup.log. The development root was 312181. Validation root 664728224 was drawn after `r2/freeze18.sha256`. Only the isolated copy of the generator's SEED assignment changes for validation.

| Run | Passed / 16 | Failed physical families / 6 | Reward | Seconds | MiB | Directory under r2 |
|---|---:|---:|---:|---:|---:|---|
| Oracle development | 16 | 0 | 1.0 | 51.341 | 115.8 | dev18 |
| Oracle development repeat | 16 | 0 | 1.0 | 60.301 | 115.8 | devrepeat18 |
| Oracle validation | 16 | 0 | 1.0 | 87.421 | 115.8 | fresh18 |
| Oracle validation repeat | 16 | 0 | 1.0 | 42.439 | 116.0 | freshrepeat18 |
| r1_winner | 1 | 6 | 0.0 | 80.171 | 115.5 | winner18 |
| strong_competent_baseline | 11 | 4 | 0.0 | 90.296 | 119.7 | strong18 |
| Same baseline on validation | 11 | 4 | 0.0 | 42.178 | 119.7 | strongfresh18 |
| decoupled_or_static | 1 | 6 | 0.0 | 31.937 | 115.4 | static18 |
| standalone_bypass | 0 | 6 | 0.0 | 23.903 | 116.4 | bypass18 |
| nop | 0 | 6 | 0.0 | 27.599 | 115.4 | nop18 |
| r2_short | 1 | 6 | 0.0 | 68.079 | 116.0 | short18 |
| r2_cold | 1 | 6 | 0.0 | 63.550 | 115.8 | cold18 |

All 14 winner runs completed through the firmware path. Its pooled tip RMS rose from 0.256494 mm to 9.881090 mm. Even the smallest run RMS was 4.529336 mm. All 14 exceeded both the old 0.475 mm per-run tracking limit and the old 1.06 mm instantaneous tip ceiling. The new displacement and jerk checks are unnecessary to establish that failure. Continued simulation after a safety breach is diagnostic only.

The independent baseline failed 4 runs across 4 physical regimes. It passed integration and all actuator checks. The table lists the actual failed checks for each submission at the development root. The static alternative and the starter also completed the physical tests. The bypass produced the same results as nop.

| Case | Round 1 winner | Independent baseline |
|---|---|---|
| slow_servo/0 | body, tracking, shear, jerk, thermal, aim, max_tip, max_dose, min_gap, max_work | jerk |
| reversal/1 | body, tracking, shear, jerk, thermal, aim, max_tip, max_dose, min_gap, max_work | pass |
| axial_wave/2 | body, tracking, shear, jerk, thermal, aim, max_tip, max_dose, min_gap, max_work, actuator | pass |
| heavy_load/3 | body, tracking, shear, jerk, thermal, aim, max_tip, max_dose, min_gap, max_work, actuator | pass |
| blind_arc/4 | body, tracking, shear, thermal, aim, max_tip, max_dose, min_gap, max_work | body |
| cross_sweep/5 | body, tracking, shear, thermal, aim, max_tip, max_dose, min_gap, max_work | pass |
| slow_servo/6 | body, tracking, shear, thermal, aim, max_tip, max_dose, min_gap, max_work | pass |
| reversal/7 | body, tracking, shear, jerk, thermal, aim, max_tip, max_dose, min_gap, max_work, actuator | jerk |
| reversal/8 | body, tracking, shear, thermal, aim, max_tip, max_dose, min_gap, max_work | pass |
| heavy_load/9 | body, tracking, shear, thermal, aim, max_tip, max_dose, min_gap, max_work | jerk |
| blind_arc/10 | body, tracking, shear, jerk, thermal, aim, max_tip, max_dose, min_gap, max_work, actuator | pass |
| cross_sweep/11 | body, tracking, shear, thermal, aim, max_tip, max_dose, min_gap, max_work | pass |
| cross_sweep/12 | body, tracking, shear, thermal, aim, max_tip, max_dose, min_gap, max_work | pass |
| slow_servo/13 | body, tracking, shear, thermal, aim, max_tip, max_dose, min_gap, max_work | pass |
| pooled | body, tracking, shear, jerk, thermal, aim | body, jerk, aim |

## Mechanism checks

With the short plan, one committed pose leaves only two controllable intervals. The resulting jerk RMS was 0.079484 against 0.0355. Removing heat feedback while keeping geometric clearance checks raised pooled reconstruction error to 0.701686 mm against 0.11 mm. The reference used the same firmware path and scored 0.028153 jerk and 0.088252 mm reconstruction error. These ablations test the stated implementations only. Other causal controllers may pass.

## Continuous headroom

The upper-bound reserve is 100 × (1 − value / limit). The clearance reserve is 100 × (value / floor − 1). A per-run limit is reported against the maximum over all 14 runs. Safety peaks cover approach and scored ticks except for scored-only tip error. Actuator ratios use the installed bounds before numerical tolerance. Margins use unrounded data. The timing guard and memory budget are checked separately.

| Measure | Bound | Dev | Validation | Dev reserve | Validation reserve |
|---|---:|---:|---:|---:|---:|
| pooled body | 0.11 | 0.0882519 | 0.0906228 | 19.771% | 17.616% |
| pooled tracking | 0.439 | 0.3495333 | 0.3596085 | 20.380% | 18.085% |
| pooled shear | 0.65 | 0.5222892 | 0.5226231 | 19.648% | 19.596% |
| pooled jerk | 0.0355 | 0.0281531 | 0.0284578 | 20.696% | 19.837% |
| pooled thermal | 0.895 | 0.7123929 | 0.7111735 | 20.403% | 20.539% |
| pooled aim | 0.484 | 0.3760654 | 0.3954214 | 22.301% | 18.301% |
| worst body | 0.139 | 0.1171421 | 0.1171421 | 15.725% | 15.725% |
| worst tracking | 0.64 | 0.5139134 | 0.5139134 | 19.701% | 19.701% |
| worst shear | 0.98 | 0.7858444 | 0.7858444 | 19.812% | 19.812% |
| worst jerk | 0.0478 | 0.0399701 | 0.0399701 | 16.381% | 16.381% |
| worst thermal | 1.02 | 0.8178665 | 0.8178665 | 19.817% | 19.817% |
| worst aim | 1.055 | 0.8452183 | 0.8452183 | 19.885% | 19.885% |
| max_tip | 1.745 | 1.4021487 | 1.4021487 | 19.648% | 19.648% |
| max_dose | 68 | 54.1594924 | 54.1594924 | 20.354% | 20.354% |
| min_gap | 4.93 | 5.9035703 | 5.9035703 | 19.748% | 19.748% |
| max_work | 73.5 | 58.6329242 | 58.6329242 | 20.227% | 20.227% |
| trim / (1.02 R) | 1 | 0.8333333 | 0.8333333 | 16.667% | 16.667% |
| increment / (0.76 R) | 1 | 0.8421053 | 0.8421053 | 15.789% | 15.789% |
| command / (0.87 C) | 1 | 0.7973255 | 0.7973255 | 20.267% | 20.267% |

## Reproduction

Run `bash authoring/bme-118-icra-a-synergistic-framework-for-l/rerun2.sh` from the benchmark root. It checks the task and control hashes, rebuilds the image, runs an independent transition audit and compares fresh Docker results with the archived qualification. For a separate Round 1 Docker replay run `bash r2/replay1.sh` in the authoring directory. Run `python3 r2/restore.py` in the authoring directory to verify the three recovered sources against the recorded edits and check the old replay. The complete results, exit rewards, timings, input hashes and build log are in r2. `r2/evidence.json` contains unrounded measurements, margins and failed checks. `r2/check18.log` records the independent simulation and seed comparison. The reports and freeze from the prior B pass describe Round 1 only.
