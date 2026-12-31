# Private source record

Chengnan Shentu, Nicholas Baldassini, Oluwagbotemi D. Iseoluwa, Radian Gondokaryono, Jessica Burgner-Kahrs. “Sampling-Based Follow-the-Leader Motion Planning for Manipulator-Mounted Continuum Robots.” Robotics: Science and Systems (RSS), 2026 per seed. Local text is arXiv:2605.11618v1, 12 May 2026. No DOI supplied. https://arxiv.org/pdf/2605.11618.pdf

Official source https://github.com/continuumroboticslab/sb-ftl-cr-planner at f030975075c9c0ebdc76b67fe8d3fae31ef0f1a3, checked against Git HEAD. Three local symlinks target the seed assets. MIT notice retained at task package root, outside the workspace. No author identities embedded in source. Theme T09_BRB, CPU physics-robotics.

| Paper | Source in pinned checkout and use |
|---|---|
| II and V-B | src/RobotModels/ContinuumRobotModel.py seg_clark_to_task and forward_kinematics_from_base, src/RobotModels/ConstantCurvatureModel.py forward_kinematics. Retain three serial constant-curvature stages, change to mm, explicit local origin, 17 inclusive points per stage. Use actual point count in homogeneous multiplication. |
| III-A, Eq 1 and IV-B, IV-D | src/MotionPlanners/GeneralMotionPlanner.py _generate_shape_library, src/MotionPlanners/SamplingBased/{SamplingNoCluster,ThresholdCluster}.py. Trim linear planner to its waypoint/candidate loop as extension site. Clustering optional and omitted. No finite-library completeness claim. |
| III-B, Eq 2, Fig 2 | src/MotionPlanners/ShapeMatching.py match_robot_to_trajectory_3point_fast, GeneralMotionPlanner.evaluate_shape_3point. Use material lengths for inserted subset and free tip rotations in place of three-point alignment. |
| III-C Eq 3, Appendix C Eq A6, V-A | src/utils/CurveUtils.py compute_shape_distance_fast, called on matched-density active samples. Code averages the two means, half the paper sum. |
| III-D Eq 4, Table A.I | src/MasterClass.py interpolate_mp handles axial symmetry. Continuous roll available to planner and penalized through base motion. |
| III-D Eqs 5–8, IV-C Theorem 4.4 | src/MasterClass.py interpolate_single_step and interpolate_se3_decoupled, ConstantCurvature.compute_base_pose_for_tip_pose. Extract SLERP and exact base solve, explicit endpoint convention. Score servo samples only. Eq 13 and Appendix D address inter-step error, no continuous safety claim. |
| V-B Tables I, V-C Table II | src/PathGenerators/PathGenerator.py C, S and robot shapes, src/MotionPlanners/OptimizationBased/DirectOptimization.py sequential optimization. Adapt path families to varying spatial curvature. Use released PCC implementation, no proprietary hardware or PRB data. |
| V-D and VI-A | 187.5 mm hardware length, observed under-bending, friction, hysteresis and model mismatch motivate synthetic calibration and global motion penalties. Hidden transmission, readout errors, load and safety limits are benchmark extensions. No patient or clinical validation. |
