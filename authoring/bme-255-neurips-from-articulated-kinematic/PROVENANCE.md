# Private provenance

Bohan Li, Shuojue Yang, Baorui Peng, Xianda Guo, Erli Zhang, Youqi Tao, Junfeng Duan, Daguang Xu, Qi Dou, Xin Jin, Wenjun Zeng, Hao Zhao, Yueming Jin. “From Articulated Kinematics to Routed Visual Control for Action-Conditioned Surgical Video Generation.” NeurIPS 2026 (seed and release README), arXiv:2605.08712v3, 25 September 2026. https://arxiv.org/pdf/2605.08712.pdf . Seed DOI empty.

Official https://github.com/arlo0o/kvlr at 3e6730dde8ef0e5a02736f47628e75f7cf5bef17 (verified local HEAD). Apache 2.0. The three links here point directly to the prefetched assets.

| Paper | Upstream path and scope |
|---|---|
| §3.2 Eq 1, C.3 Eqs 25–29 | KVLR/utils/action_utils.py lines 338–577, _compute_keypoint_velocities_and_accels, render_skeleton_maps, build_camera_intrinsic. The hot path for this task. generate_skeleton_maps_from_pth (578 ff) normally orchestrates the annotation loader and calls these. |
| §4, D.2–D.6 | Same file, extract_pose_sequence_from_pth and generate_skeleton_maps_from_pth consume the recovered annotations. The CAD tracker and archive read_utils_copy{,2} are absent from git. Replace these dependencies with a rigid metric needle-driver phantom and a new inverse tracking extension. Projective distal matching, recovery under occlusion, and part Dice reflect D.4–5. Stereo and biased absolute proprioception are task-specific measurements. |
| §5, C.1 Eqs 22–24 | scripts/evaluate_video_metrics.py is the video fidelity entry point. The separate action evaluator is not included in the release. C.1 uses projected tubes, symmetric distance, temporal overlap and flicker. We evaluate upstream fields against the clean phantom directly, without video segmentation or image-generation scores. |
| §§3.3–3.4 Eqs 2–6, C.4–5 Eqs 30–46 | KVLR/models/action_encoder.py, HierarchicalModalityExpert, TokenLevelGating, CapacityPredictor, sparse_topk_fusion, compute_kinematic_prior_loss and compute_spatiotemporal_consistency_loss. Downstream consumers, outside benchmark scope. |
| §3.5 Eqs 7–9, C.6 Eqs 47–57 | KVLR/models/kvlr_student.py, models/adaptive_exec/{criticality_head,token_scheduler,temporal_refresh,feature_cache}.py under KVLR, KVLR/losses. Downstream student, outside scope. |

Follow the code where it differs from C.3. Use 30 Hz central 3D differences, perspective differential and 3D acceleration norm, with one-sided velocity and zero endpoint acceleration. Use fixed bone paint order, mean endpoints and local angle scalars. Adapt saturation to the phantom scale, use SI internally, remove pickle/file lookup, torch tensor branches and missing-dependency fallbacks, fix frame aliasing at the last endpoint and omit shaft extension. No checkpoint, patient data or source videos. §6 and B.1–2 delimit use to research simulation and caution against clinical interpretation.

## Round 1

Rechecked local HEAD 3e6730dde8ef0e5a02736f47628e75f7cf5bef17. The frozen module prefix and projection, motion and painting operators remain unchanged. Separate telemetry buses, cable mixing, burst-delayed camera packets, independent associations and sensor-response probes are benchmark simulation choices. They do not assert that the source paper used this instrumentation. The new inverse tracker plugs into the same pre-render pose path.

The winning submission was recovered from the Harbor trial identified by HARBOR-SOL62M-R0.json. In a disposable directory, a-controls/r0_winner/recover.py replays the nine file-writing blocks in the original session, removing only external temporary backups and unrelated test invocations. The JS template strings in those blocks have doubled backslashes and no interpolations. The receipt records source trajectory and restored file hashes. This recovery script is for the inspected local trajectory only.

## Round 2

Local upstream HEAD rechecked at 3e6730dde8ef0e5a02736f47628e75f7cf5bef17. The kinematics-to-fields path still uses the same adapted operators. A rotating registration residual, wrist-dependent distal readout and intermittently unstable per-view digital stabilization are synthetic instrument and observation models for this benchmark. No claims about the source system's acquisition artifacts or clinical errors are implied.

The winning submission comes from the trial recorded in HARBOR-SOL62M-R1.json. In a-controls/r1_winner, recover.py takes the archived trajectory.json followed by the round-one starter path. Replay uses nine inspected code edits. The step-59 experiment saved v8 before trying a filter change and step 63 restored v8, so step 53 determines the final module. Backup, test and temporary fixture operations are omitted. The JSON receipt records both hashes. Compare the archived replay to r2-results/original-results.json, copied from the trial verifier.
