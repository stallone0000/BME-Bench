# Private grounding and distribution documentation

Yifei Yuan, Ghaith Androwis, and Xianlian Zhou. “SMAT: Staged Multi-Agent Training for Co-Adaptive Exoskeleton Control.” IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2026. Venue and year from seed and repository citation. Full text read from paper.txt, arXiv:2603.07618v2, 3 Nov 2026, https://arxiv.org/pdf/2603.07618v2.pdf . No DOI supplied.

Official source https://github.com/fitz-yuan/smat-exo at b147cf20c1e3541a7786a5aa0304e125c213575e (verified checkout). The three local links resolve to prefetched originals. Preserve the accompanying upstream attribution below with the benchmark distribution outside the blind workspace. Apache 2.0 license accompanies the source.

| Paper | Files relative to upstream-repo | Correspondence |
|---|---|---|
| II.A, Fig. 1 | rl_train/train/policies/rl_agent_exo.py, rl_train/envs/myoassist_leg_imitation_exo.py | Two actors, critic, mirrored exo forward, current plus two old bilateral hip frames and three command frames. |
| II.B, Alg. 1, Tables I–II | configs/stage*.json, rl_train/run_train.py, rl_train/envs/environment_handler.py, rl_train/train/policies/rl_agent_base.py and rl_agent_exo.py | Load across widths, reset exo, freeze human then restore learning with two additional torque inputs. |
| Eqs. 1, 2a–e | rl_train/envs/myoassist_leg_base.py and myoassist_leg_imitation.py, rl_train/reference_data/segmented.npz, models/26muscle_3D/myoLeg26_BASELINE.xml and myoLeg26_hipexo_passive.xml | Imitation, speed, effort, activation change at 20 ms. Device inertia added at zero torque. |
| Eqs. 3–6, III.A, Fig. 5 | rl_train/envs/myoassist_leg_base.py (_calculate_base_reward, _calculate_exo_assistance_power_sign_reward and _calculate_exo_assistance_power_reward), models/26muscle_3D/myoLeg26_hipexo_low_torque.xml and myoLeg26_hipexo.xml | Hip activation, signed squared assistance at 6 Nm, then normalized power less amplitude, saturation and rate costs at 25 Nm. Hip imitation disabled. Constraint and force costs. Released checkpoints predate configs, in particular the source documents a different direction reward for released stage 3. |
| II.C–E, III.B–C, IV, Eq. 7, Tables III–IV | hardware/exo_policy.py, checkpoints/stage4_coadaptation/model.zip (policy.pth exo subnetwork), rl_train/analyzer/gait_analyze.py, rl_train/run_policy_eval.py | 50 Hz symmetric deployment, flexion positive, normalized torque scaled by preset limit. Simulation torque analysis. Human trials at 0/10/15 Nm and speed evaluation at 0.6/1.2/1.8 m/s are paper results, no participant data supplied. Signed power means use all samples in the denominator. Encoder vs anatomical mismatch motivates task. |

## Scope

Reuses the deployed stage-four actor and its own recurrent input/output convention, bilateral gait from the segmented reference and normalized assistance objectives. Tests causal adaptation under changing mechanical fit, delay and effort in a reduced sagittal simulator. These perturbations and evaluation windows are benchmark extensions. No claim to rerun the 320M + 160M + 1.1M + 66M training steps, reproduce the full 26-muscle simulator, validate metabolic benefit or operate hardware. The paper's five healthy volunteers walked at 1.25 m/s under supervision with stop and software limits.

## Accompanying attribution (upstream NOTICE)
SMAT-Exo
Copyright 2026 Yifei Yuan, Ghaith Androwis, Xianlian Zhou

This project is derived from MyoAssist (https://github.com/neumovelab/myoassist,
commit c108837), Copyright NeuMove Lab, Northeastern University, licensed under the
Apache License, Version 2.0. MyoAssist includes MyoSuite
(https://github.com/MyoHub/myosuite), Copyright (c) Facebook, Inc. and its affiliates,
licensed under the Apache License, Version 2.0.

Changes relative to MyoAssist commit c108837:

Modified files
  rl_train/run_train.py                         parent-session tracking, inherited train logs, checkpoint path check
  rl_train/run_policy_eval.py                   evaluation of a chosen checkpoint, exo torque report
  rl_train/envs/environment_handler.py          cross-dimension policy loading (extended observations), exo actor re-initialization
  rl_train/envs/myoassist_leg_base.py           hip-muscle, exo assistance and exo action-rate rewards; target-velocity sampling fix
  rl_train/envs/myoassist_leg_imitation.py      reward bookkeeping for the new terms
  rl_train/envs/myoassist_leg_imitation_exo.py  exo torque and exo history observations
  rl_train/train/policies/rl_agent_base.py      actor freezing
  rl_train/train/policies/rl_agent_exo.py       separate human/exo actors, symmetric exo forward, network resets
  rl_train/train/train_configs/config.py        new reward weights and exo options
  rl_train/train/train_configs/config_imiatation_exo.py  new policy options
  rl_train/analyzer/*.py                        exo torque and power analysis
  rl_train/utils/*.py                           train-log handling
  models/26muscle_3D/myoLeg26_hipexo*.xml       26-muscle model with an attached hip exoskeleton

Added files
  configs/, checkpoints/, hardware/exo_policy.py

Removed from the MyoAssist distribution
  ctrl_optim/, docs/, myosuite/simhive/, myosuite/agents/, myosuite/tests/,
  and models, meshes and tutorials not used by SMAT

## Round 1 simulation extensions

The stage-four weights, deployment histories, bilateral stride and upstream attribution above still apply. The new relative inertial device, changing posture and cuff position, synthetic bilateral recruitment and torque-dependent activation-envelope readout are benchmark models. They extend the encoder mismatch and assisted walking scenario. Neither the channel model nor the derived effort-scaled targets are reported participant observations. The mechanical feedback, normalized signed-power convention, saturation and request-change trade-offs remain linked to the deployment and reward files in the source map. See ground.py for an executable comparison against the checkout.
