# Round 1 engineering report

## Scope and upstream integration

The task extends the endoscopic needle forecasting bench. Its use is limited to simulation. It makes no clinical efficacy claim. The earlier B and C reports in this directory cover Round 0. The source ledger and private license are retained. The pinned checkout's collator, direction map and confidence rasterizer match the supplied files byte for byte. The adapted evaluator still integrates masked soft compass actions and continuous magnitudes. Native keyframe ADE, discrete Fréchet and endpoint distances remain in the scores. The latter two carry asymmetric penalties for advancing too far and finishing short along the expert's local motion.

The previous winner recovered a moving half-ellipse, registered tissue and extrapolated mean jig timing with a latent phase posterior. A dry arc does not determine the loaded path. Two strokes may have nearly identical prefixes while preload changes angular progress and center displacement in a common tilted plane. The 24 independent jig repetitions now include measurements of both quantities. A 21-sample, three-axis pre-drive indentation record accompanies each repetition and the target. The fixture has unknown mixing, nonlinear coupling, jittered engagement and relaxation, offset drift, sensor spikes, saturation and independent variation. The four mechanical regimes cross the twelve existing visual and kinematic profiles sampled per movie. Neither the profile nor fixture label is transmitted.

Each scored run includes 3,072 independent movies in 384 mixed batches. There are 768 per fixture, exactly 192 at each cut and spacing combination. The verifier alone holds target truth. The stream carries prefix crops, prefix-only spline pins, confidence, independent jig radius tracks, pre-drive pulses and independent jig displacement tracks. There is no target displacement track, target future frame or update after the cut. Input preservation, row independence, fresh-instance determinism, response to changed calibration and response to a changed goal are tested. The last probe now uses matched fresh states. This prevents recurrent state advancement from masquerading as sensitivity. Float32 replay, step and acceleration bounds and the RAM limit apply separately from the six scores. Only an idealized singleton shape and finiteness check is public.

## Reference and calibration

The reference estimates tissue motion, derives a robust pulse contrast and fits a regularized cross-axis response to the jig radius angles and center trajectories. It regularizes temporal curvature, reprojects the predicted center shift, and jointly refines the shank, caps, tip pins, projection, oscillation and timing. The navigator balances angular calibration against position tracking under the actuator limits. All fitted quantities are local to one input row.

The development panels use seeds 31947207 and 489583751. Their aggregate scores set initial pooled and local budgets near 18.2% and 19.7% headroom. A provisional check on 1490012278 and 881386044 passed, but late-drag landing headroom was 14.26% and early-yield advance headroom was 24.19%. This became calibration data. The two ceilings changed from 3.1039 to 3.1800 and from 2.8482 to 2.8100 respectively. The solver and physics were unchanged. All final runs use the revised grader.

The final validation panels were drawn after the freeze and use (1004131726, 897255596). The validation verifier differs only in these two seeds. The independent checks in `r1/final-audit.log` confirm 6,144 distinct movie seeds across development and validation, all 30 public limits and the analytic lead, shortfall and Brier examples. No pooled check is redundant given the local ceilings.

## Docker results

The offline ARM64 image used the specified tag, a two-CPU quota, all four thread caps at two and a 3 GiB cgroup limit. The times below include interpreter startup, smoke, behavioral probes and all streaming and scoring inside test.sh. The timeout multiple uses the complete 600 second verifier allowance. Peak memory comes from the cgroup including the verifier and its children.

| Run | Reward | Checks | Seconds | Timeout multiple | Peak MiB |
|---|---:|---:|---:|---:|---:|
| bench-dev4 | 1.0 | 50/50 | 76.513 | 7.84× | 514.7 |
| bench-val4 | 1.0 | 50/50 | 119.489 | 5.02× | 514.6 |
| bench-r0_winner | 0.0 | 20/50 | 375.436 | 1.60× | 530.4 |
| bench-strong_competent_baseline | 0.0 | 20/50 | 152.978 | 3.92× | 512.5 |
| bench-decoupled_or_static | 0.0 | 20/50 | 139.471 | 4.30× | 512.7 |
| bench-standalone_bypass | 0.0 | 49/50 | 171.934 | 3.49× | 512.5 |
| final-nop | 0.0 | 16/50 | 156.506 | 3.83× | 512.3 |

The parallel stress runs used a sequential render/predict schedule, with up to seven competing two-CPU containers from this task on a busy shared host. The four reference times in that experiment were 183.036 s, 189.928 s, 180.716 s, 212.250 s. These passed but missed the runtime target. The final verifier renders the next independent batch while the worker processes the current one. It withholds the packet until scoring the current reply. No thresholds, solver, seeds or scoring logic changed. Under that schedule the unpinned oracle pair took 296.762 s and 294.842 s while competing with other jobs. A first paired-core development run on cores 5 and 6 took 187.727 s. Its verifier completed and saved the full result, although the outer shell subsequently exited with a logging error after an edit to the runner. Affinity trials with rendering and prediction separated on cores 15 and 16 took 208.498 and 157.201 seconds. All of these checks returned 1.0. Wall time depends on host contention. 

The two reference timings in the table use cores 5 and 6 (3.9 GHz maximum on this host), one pinned run at a time with the same two-CPU quota. These cores remained shared. The runner waited for the one-minute host load to fall below 29 before starting each of these measurements. See r1/load.log. All five controls in the table ran with the final schedule. The winner used CPU pair 5,6. The linear and rigid controls used 15,16 and the standalone control used 8,9. Nop was unpinned. The control times include host contention. The original verifier is preserved under `r1/sequential-tests`. The four controls run under both schedules produced identical pooled and local scores.

All recorded executions of each oracle panel with the final thresholds agree exactly in all pooled and local means and the three replay and motion maxima. Maximum component replay difference was 0.000183 px, maximum step 10.0409 px and maximum step change 4.3184 px/frame².

## Control evidence

The archived trial ended in `tDzq9wL`. The files in `a-controls/r0_winner` are the results of replaying the six file-writing commands, including all later corrections. A second extraction using the completed shell commands instead of the session events produced identical bytes. See `r1/winner-replay.log`. The only addition is the installation script. The new optional hook leaves this solver's original inputs and call signatures intact.
All three Python files also match the final byte counts in the archived directory listing. The archived Harbor verifier reported reward 1.0 with pooled ADE 0.838741 px. The unchanged code completes all 3,072 movies here and passes the 20 non-score checks. Each of the 30 accuracy checks rejects it. The linear baseline has the same failure pattern.

The strong control uses the full visual estimator, robust probe contrast, a multiaxis linear transfer model for both jig tracks, temporal smoothing and the same feedback head. The static control retains nonlinear load-conditioned timing with rigid mounting. The standalone control runs a complete forecast and tracks the plan carried in context independently of the supplied step goal. The starter is unchanged for nop.

| Control | Failed regimes | ADE | Landing | Advance | Velocity | Acceleration | Brier | Failed checks outside scores |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| r0_winner | 4/4 | 3.28777 | 7.27643 | 7.14533 | 0.75774 | 0.38930 | 0.31817 | None |
| strong_competent_baseline | 4/4 | 2.43916 | 6.74353 | 5.58119 | 0.59178 | 0.31219 | 0.27217 | None |
| decoupled_or_static | 4/4 | 2.70023 | 6.01268 | 5.71765 | 0.61106 | 0.32767 | 0.29659 | None |
| standalone_bypass | 0/4 | 1.05104 | 2.70914 | 2.27597 | 0.27048 | 0.21901 | 0.18703 | anti_bypass.policy_uses_guidance |
| nop | 4/4 | 19.72822 | 78.03628 | 31.49320 | 3.21884 | 0.61698 | 0.88889 | integrity.modified.guidance_extrapolation.py, integrity.modified.model.py, anti_bypass.guidance_uses_demos, anti_bypass.policy_uses_guidance |

## All binding scores

Headroom is 100 × (1 − mean / ceiling). Each row is a separate mandatory check. Means below are rounded for display.

| Scope | Score | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | ade | 1.2849 | 1.051036 | 18.20% | 1.067050 | 16.95% |
| pooled | landing | 3.3119 | 2.709143 | 18.20% | 2.754001 | 16.85% |
| pooled | advance | 2.7824 | 2.275972 | 18.20% | 2.283765 | 17.92% |
| pooled | velocity | 0.3307 | 0.270480 | 18.21% | 0.273384 | 17.33% |
| pooled | acceleration | 0.2677 | 0.219007 | 18.19% | 0.222723 | 16.80% |
| pooled | brier | 0.2286 | 0.187028 | 18.19% | 0.189353 | 17.17% |
| early_yield | ade | 1.3435 | 1.078828 | 19.70% | 1.102222 | 17.96% |
| early_yield | landing | 3.4760 | 2.791258 | 19.70% | 2.929372 | 15.73% |
| early_yield | advance | 2.8100 | 2.287119 | 18.61% | 2.277791 | 18.94% |
| early_yield | velocity | 0.3236 | 0.259821 | 19.71% | 0.259623 | 19.77% |
| early_yield | acceleration | 0.2506 | 0.201207 | 19.71% | 0.196069 | 21.76% |
| early_yield | brier | 0.2319 | 0.186214 | 19.70% | 0.185312 | 20.09% |
| late_drag | ade | 1.2482 | 1.002314 | 19.70% | 1.025308 | 17.86% |
| late_drag | landing | 3.1800 | 2.492467 | 21.62% | 2.551324 | 19.77% |
| late_drag | advance | 2.6534 | 2.130682 | 19.70% | 2.228720 | 16.01% |
| late_drag | velocity | 0.3039 | 0.244065 | 19.69% | 0.250332 | 17.63% |
| late_drag | acceleration | 0.2417 | 0.194124 | 19.68% | 0.200425 | 17.08% |
| late_drag | brier | 0.2273 | 0.182482 | 19.72% | 0.181032 | 20.36% |
| elastic_recoil | ade | 1.3579 | 1.090363 | 19.70% | 1.113311 | 18.01% |
| elastic_recoil | landing | 3.6645 | 2.942609 | 19.70% | 2.925509 | 20.17% |
| elastic_recoil | advance | 3.0657 | 2.461786 | 19.70% | 2.442841 | 20.32% |
| elastic_recoil | velocity | 0.3920 | 0.314746 | 19.71% | 0.326111 | 16.81% |
| elastic_recoil | acceleration | 0.3367 | 0.270372 | 19.70% | 0.281354 | 16.44% |
| elastic_recoil | brier | 0.2414 | 0.193805 | 19.72% | 0.201201 | 16.65% |
| shear_retention | ade | 1.2860 | 1.032638 | 19.70% | 1.027360 | 20.11% |
| shear_retention | landing | 3.2506 | 2.610239 | 19.70% | 2.609800 | 19.71% |
| shear_retention | advance | 2.7700 | 2.224300 | 19.70% | 2.185708 | 21.09% |
| shear_retention | velocity | 0.3279 | 0.263287 | 19.71% | 0.257470 | 21.48% |
| shear_retention | acceleration | 0.2619 | 0.210325 | 19.69% | 0.213044 | 18.65% |
| shear_retention | brier | 0.2311 | 0.185610 | 19.68% | 0.189868 | 17.84% |

## Reproduction

Build `environment/` with the tag `bmebench-a-bme-294-miccai-sutureformer-learning-surgi:r1`. From this authoring directory invoke `CORE_PAIR=5,6 ./run oracle check-dev` and `CORE_PAIR=5,6 TESTS_DIR="$PWD/r1/validation-tests" ./run oracle check-validation`. Run each named control with `./run CONTROL check-CONTROL`. Each invocation installs into a fresh workspace. The audited output directories listed in the table are under `r1/`. Each contains the reward, full JSON results, wall time, cgroup peak and log. The file `r1/frozen.sha256` covers the final public and private task files. Earlier pilot runs and the retired provisional panels are excluded from the final tables.
