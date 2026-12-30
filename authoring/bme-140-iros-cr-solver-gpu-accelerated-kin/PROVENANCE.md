# Private provenance

Heqing Yang, Yang Yi, Linqing Zhong, Linjiang Huang and Si Liu. “CR-Solver: GPU-Accelerated Kinematics Solver for Tendon-driven Continuum Robots.” IROS 2026 (venue and year per supplied seed). Full text read from paper.txt, arXiv:2607.11340v2, 21 July 2026, https://arxiv.org/pdf/2607.11340.pdf . No DOI supplied. Read-only source https://github.com/noietch/cr-solver at 1fca0a5a0402afa187d53be678a2cd9349cb72f0 (git HEAD checked). Apache 2.0, copyright 2026 CoLab, no separate NOTICE.

| Full-text anchor | Checkout path and operator |
|---|---|
| III-A, Fig. 2, (1)–(3) | cr_solver/robots/cc_robot.py CCRobot._forward_kinematics.build_transform and chained section poses, cc_robot_extend.py for variable lengths |
| III-B (4)–(5) | cr_solver/robots/tdcr_robot.py TDCRModelConfig.from_config, TDCRRobot.calculate_tendon_length_single_section and calculate_tendon_lengths. The latter flattens separate local lengths. The paper also sums along the routing. We use proximal sums through each termination disk. |
| IV-A (6)–(10), V-B (18) | cr_solver/costs/cc_costs.py pose_cost, limit_cost, world_collision_cost, self_collision_cost. cr_solver/geom/collision_cc_robot.py at_state, build_self_collision_pairs and compute_world_collision_distance |
| IV-A (11)–(15) | cr_solver/solver/traj_optimizer.py optimize_tdcr, cr_solver/costs/tdcr_costs.py tendon_length_velocity_cost, tendon_length_acceleration_cost. Swept sphere pairs in RobotCollision.get_swept_capsules and cc_costs.continuous_collision_cost |
| IV-A (16), IV-B Fig. 3, (17), IV-C | traj_optimizer.py optimize_tip_traj_follow batches IK then refines pose, limits, smoothness and collision factors. Tendon time costs live separately in optimize_tdcr. Joint path following with actuation and strict verification combines these paths. |
| IV-B Algorithm 1 | cr_solver/solver/ik_solver.py solve_ik, solve_ik_with_coll, solve_ik_best. Quasi-random seeds, coarse batched least squares, sort and refine. |
| IV-B Algorithm 2 | cr_solver/solver/motion_planner/prm.py ParallelPRM.build_roadmap, _connect_nearest_neighbors, _plan_attempt (weighted shortest path), _build_trajectory and traj_optimizer.py optimize. Context for point-to-point baseline, not a required roadmap for path following. |
| V-B–D, Tables I–III, Figs. 4–7 | benchmark/ik/ik_eval_with_coll.py, benchmark/mp/mp_eval.py and benchmark/mp/constrain_motion_planning.py, configs/robots/cc_con_tdcr.json. 3/4 sections, ten samples per section, 1,000 open and 100 clutter IK poses, 296 planning pairs, 150-waypoint square, sinusoid and letter paths. |
| VI | Soft penalties have no hard guarantee. No patient-derived limits or clinical efficacy claims. We use a scaled synthetic bench phantom with explicit mechanical margins. |

The benchmark specializes fixed lengths and spherical clutter, varies obstacle positions with time and adds measured-response scenarios as a synthetic robustness extension. The upstream JAX backend, GPU throughput tests, visualization and comparison-only MATLAB software are unnecessary for these small trajectories. The public numeric kernels are trimmed ports to batched NumPy, with straight-limit handling, derivative-friendly bend coordinates and an offline CPU solver interface. See A-REPORT for execution and tests.

## Repair execution map

The repaired solution extends the exploration and candidate-selection principle of IV-B and Algorithm 1 to complete command paths. The optional local aperture fit, distributed motion initialization and pose-only start in solution/traj_optimizer.py are benchmark adaptations. The refinement in solution/tracking.py assembles local transform derivatives, calibrated command Jacobians, prefix motor operators and simultaneous contact gradients for the path objective of (16) with (17). The three drive histories, moving exclusion surfaces, jerk and order-four metrics are benchmark extensions. The independently replayed disk geometry and motor projections in tests/physics.py verify the outputs of the cleaned robot modules against III-A and III-B.
