# Private grounding

Tianyi Song, Sierra Bonilla, Xinwei Ju, Evangelos Mazomenos, Danail Stoyanov, Adam Schmidt, Omid Mohareri, Sophia Bano, Francisco Vasconcelos. “Track2Map: Online Deformable SLAM with Motion-Aware Pose Optimization in Robotic Surgery.” MICCAI 2026 (venue per official README and seed). arXiv:2607.08408v1, 9 July 2026. https://arxiv.org/pdf/2607.08408.pdf . Seed has no DOI.

Official source https://github.com/styufo/track2map at 4076bd9cd04fa4fc0ba83838356a1ef9d6253c3e verified by git rev-parse. Local paper.pdf, paper.txt and upstream-repo are links to the shared snapshot. No project-level license file was found. Retain for benchmark review and check redistribution rights before release.

|Full text|Pinned implementation|Benchmark boundary|
|---|---|---|
|§2, Fig 1, §3.1|run.py _ensure_cotracker_tracks_online_prefix, _init_deformation_from_cotracker, src/utils/foundation_model.py|Start after correspondence and depth estimation. Simulate metric samples at known material identities, omitting pretrained networks and RGB.|
|§2.1 Eq 1|run.py 880–936 _estimate_motion_from_flow_components|Retain tensor gate with all eligible tracks, expose diagnostics for online decisions.|
|§2.1 Eq 2|run.py 1172 onward _solve_rigid, _estimate_vo_transform_svd|Retain proper SVD kernel, replace noisy alignment policy in run.py.|
|§2.1 Eq 3|src/utils/pose_utils.py, run.py _compose_pose|Unchanged exponential and right-composition on c2w as in code. Paper writes left increments on world-to-camera.|
|§2.2 Eq 4|run.py 3020–3103, src/utils/flow_utils.py reproject|Replace integer depth image indexing with continuous sampled stereo depth, keep camera rays and world transformation.|
|§2.2 Eq 5|run.py 2855–2942, src/scene/deformation.py ExplicitSparseDeformation.init_topology, interpolate, get_deformed_means, init_anchors_from_flow|CPU, float64, mm-scaled sparse topology and weighted flow. Fixed reference controls, predict absolute offsets. Upstream uses exponential of Euclidean distance.|
|§2.3 Eqs 6–8|run.py fit, _pose_track_loss, warmup_pose, src/scene/deformation.py, src/utils/renderer.py|Retain geometric and projection consistency problem, local stretch regularity. Score Gaussian means and their projections directly. No photometric rasterization or learned color.|
|§3.1–3.2 Fig 2, Tables 1–3, limitations p8|scripts/perturb_stereomis_groundtruth.py add_pose_noise, scripts/eval_track2map_metrics.py _pose_errors, _relative_pose, compute_pose_metrics_with_rows, src/utils/inference_policy.py|Absent and noisy priors, camera holds and confounders including axial motion, tool occlusion, coherent tissue. Metric c2w translation and rotation without alignment. Additional phantom-specific strain, withheld overlay and orientation checks. No clinical safety threshold or real-time claim in source.|

## Extraction audit

The upstream pose_utils.py file and public pose_utils.py are byte-identical. In operators.py the original flow statistic is under Motion. The sparse map keeps the topology and interpolation routines with device and precision changes. Its decay constant is 0.57 per mm for this lattice. The gate consumes arrays of correspondences instead of dense images. In run.py the SVD kernel is retained inside Reconstruction, and in deformation.py the anchor aggregation helper uses mm bounds and the ray lift uses direct sampled axial depths. The published clinical results and original evaluation data are outside the task. Clamped edge conditions, the physical bounds and all score cutoffs are benchmark choices.
