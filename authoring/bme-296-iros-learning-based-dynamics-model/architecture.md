# Role A verification

## Engineering scope

The manufactured bench has 288 serial three-section assemblies divided among 12 physical profiles. The independent NumPy plant integrates velocity lag, tendon excursion, three memory bands, an additional sliding stop, load-sensitive cross-section transmission, nonlinear strain and damped second-order bending. Its rigid transforms integrate three untwisted constant-curvature sections in SI-derived millimetre units. Optical noise affects calibration and controller feedback. All scores use noiseless plant geometry. This is a synthetic interventional robotics test, with benchmark-specific engineering limits and no clinical validation.

Each profile combines routing and material variations with a changing payload and a different motion bandwidth. Profile order in the private tables follows the rows of `tests/phantom.py`.

| Group | Dominant physical challenge |
|---|---|
| 1 | Low drag, stiff recovery, slow sweep |
| 2 | Strong friction, slower recovery |
| 3 | Inertial response under a substantial load |
| 4 | Strong mechanical coupling across sections |
| 5 | Heavy and rapidly varying loading |
| 6 | Compliant, lightly damped sections |
| 7 | Fast scan on a stiff backbone |
| 8 | High drag combined with routing interactions |
| 9 | Slow loaded reversal with momentum |
| 10 | Strongest routing perturbation with high load |
| 11 | Highest reference bandwidth with friction |
| 12 | Simultaneous high inertia, load and speed |

## Execution evidence

The image includes the actual upstream NormedGruCell, recurrent residual dynamics and policy constraint source. The locked Session drives all three. Every measured warm-up and predicted step calls the gated cell. The held-out prediction runs feed the estimated bends back 48 times. The constrained output of Policy.recur_forward is the only action source for all 120 closed-loop intervals. No task path accepts a replacement executable. Prefix digests protect the compulsory source. The two editable tails implement session-specific estimation and feedback. A separate process advances the hidden plant and computes the five axes from binary arrays. No hidden dynamics parameters or future observed states are passed into the session. This separates ordinary implementations from grading code but is not a hostile-code sandbox.

The private `crosscheck.py` comparison on 1,000 bends and 64 drive transitions agreed to 2.28e−13 in the pose fields and 8.89e−16 in factory memory. Public smoke checks only the interface. The private notice and paper-to-source map are stored beside this report.

## Reference and calibration

A regularized multi-output fit estimates increment coefficients for each assembly. The model projects the three recurrent cable banks to section coordinates, includes lagged bends and load interactions, and models nonlinear strain in local bending coordinates. Control uses a differentiable 45-step rollout with residual state feedback. A quadratic approximation around the straight arm conditions a limited-memory quasi-Newton solve. Pose, speed changes, effort, slew, stroke and saturation terms interact in that solve. The first 30 commands execute before any new readings. There is no stochastic neural training.

Early calibration showed excessive strokes with weak regularization. The current conditioning and penalties fixed those excursions. A three-trace preliminary holdout at seed 835147829 exposed forecast tail errors. Removing a correlated saturating basis reduced prediction RMS across three diagnostic seeds. The final benchmark uses twelve held-out traces per assembly to make profile measurements more stable. The development seed is 1591037. The first stress suite draws new assemblies, traces, measurements, payloads and paths using seed 582417609. It uses the same twelve physical profile definitions. `fresh.py` replaces only the seed in the verifier for those runs. A second stress suite uses seed 712458305 after the final safety rule was fixed. Run it with `bash blind.sh oracle blind`. Its original peak error bound of 11.9805 mm exceeded the 11 mm tool limit. Both stress suites are now regression tests. The final controller performs a second restricted optimization with an explicit clearance penalty for risky plans. No threshold was relaxed to address the breach. The final independent holdout uses seed 613349176, first evaluated after this change. Run it with `bash holdout.sh oracle holdout`.

The final frame interlock uses the worst displacement bound for a rigid instrument point within 100 mm of the tip. A rotation by angle A displaces a point at radius r by at most 2r sin(A/2). Translational miss adds by the triangle inequality. This one physical clearance budget addresses simultaneous angular and translational excursions. The separate position and angular RMS objectives still apply. The 11 mm value and 100 mm radius are phantom design choices.

## Interpretation

All five pooled metrics are binding. Each metric also has a ceiling in every regime. No single high-error regime can be offset by a good one. The absolute interlocks apply to individual commands and frames. Relative headroom is 100 × (1 − measured / limit). Hard safety constraints and individual regime ceilings are guardrails. Exact format, finite output, speed, zero-net-extension and source integrity are binary requirements. There is no timing term in the reward.

All recorded runs use the prescribed CPU image, `--rm`, two CPUs, the four thread limits, a 3 GiB memory cap and disabled networking. Rebuild using the prescribed development tag, then run `./run.sh oracle`, `./run.sh oracle fresh`, or `./run.sh CONTROL` from this directory. The runner captures the final reward and cgroup peak after the verifier.

Across all four suites the five pooled RMS margins range from 17.28% through 23.40%. Individual guardrails have different margins. In particular the corrected regression case reaches 10.723 mm against the absolute 11 mm envelope. The independent holdout reaches 3.197 mm travel and 3.384 mm/s command change. These are single-sample safety tests, outside the five pooled calibration targets.
