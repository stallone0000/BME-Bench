# Private grounding record

Jun Zhou, Bingchen Gao, Kai Wang, Jialun Pei, Pheng-Ann Heng and Jing Qin. “Landmark-Free Preoperative-to-Intraoperative Registration in Laparoscopic Liver Resection.” IEEE Transactions on Medical Imaging, 2025. Seed venue IEEE TMI. The supplied manuscript is arXiv:2504.15152v1, 21 April 2025, with placeholder issue fields. The seed provides no DOI. [Full text](https://arxiv.org/pdf/2504.15152.pdf) and [publication linked by authors](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=11016089).

Official repository https://github.com/junzastar/self-p2ir at 60d6c1b30d57148e6bc0c97fd1fab0f68cc0f079 (verified HEAD). Local paper.pdf, paper.txt and upstream-repo are links to the prefetched originals. No root license file or attribution header in the extracted operators was found. Keep this record with the internal benchmark.

| Paper | Source in pinned checkout | Benchmark boundary |
|---|---|---|
| III, IV-A/B, Fig 3 | datasets/dataset.py get_item, models/mynetwork.py DeformRegis.forward | Complete CT mesh, partial calibrated observation, rigid transform followed by object-space deformation and camera reprojection. Synthetic occluders replace hospital data. |
| IV-C (1–2), V-D Table V, VI | lib/geometry.py depth2pointcloud, Pixels2Camera, datasets/dataset.py lines 229–234 | Lift depths with the real camera operator. The repository loads offline scale files, it does not implement the manuscript's PCA preprocessing here. Recovery of unknown scale is part of the task. |
| IV-D.1 (3–6) | models/lepard/backbone.py, position_encoding.py, transformer.py, lepard.py Pipeline.forward | Cut at projected descriptor outputs. Simulate noisy spatially correlated descriptor fields and aliases, without claiming to run the learned front end. |
| IV-D.1 (7–9), Table I | models/lepard/matching.py Matching.forward, models/lepard/procrustes.py SoftProcrustesLayer.batch_weighted_procrustes | Retain bidirectional softmax product and determinant-corrected weighted rigid fit. Use the implementation's source-to-target convention. |
| IV-D.2 (10–12), Figs 5,12 | models/NDP_base.py Deformation_Pyramid.warp and NDPLayer.forward, models/NDP_deform.py optimize_deformation_pyramid, models/structure_adaptor.py attention, models/mynetwork.py lines 150–223, models/rigid_body.py euler_to_SO3 | Keep hierarchical scene flow composition, gated local deformation and pose application. Replace learned branches by patient-specific reduced mode responses. Estimate weights per frame. |
| IV-E (13–14), V-B/C | models/mesh_render.py MeshRender.forward, lib/geometry.py, lib/loss.py, models/NDP_lossF.py compute_truncated_chamfer_distance, tester.py | Independent calibrated first-hit rasterization, silhouette Dice loss and symmetric visible geometry. Use noiseless phantom targets. Add material, strain, calibration and safety checks to expose invisible-surface collapse. |
| V-D Figs 14–16, VI | datasets/dataset.py augmentation, tester.py | Vary visibility, deformation and noise. The phantom supplies full truth including hidden tissue, unlike in-vivo labels. |

The two-GPU training schedule of V-A and external checkpoints are outside this operator task. The pinned tree contains real separable CPU-portable source despite optional legacy binary extensions. No model download or patient data is necessary. The benchmark thresholds are synthetic engineering criteria and carry no clinical certification.

## Extraction and execution details

`extract.py` records CPU and float64 edits to `environment/models/operators.py`. The original camera grid used a hard-coded CUDA device and random subsampling. The benchmark keeps the full ordered positive-depth cloud. The correspondence code starts after the learned feature projection, retains the unmasked dual normalization, and uses a prescribed temperature. The SVD path keeps the input dtype and uses exact weight normalization for valid nonzero support. The wrapper classes in `models/matching.py` and `models/deform.py` retain the match selector and point-cloud loading adapter from `models/lepard/matching.py` and `models/NDP_deform.py`. The learner must implement the missing methods there.

The reference also calls the original `models/structure_adaptor.py` attention kernel on a reduced set of spatially distinct target descriptors to regulate mode penalties. It uses a two-level gated motion decoder in place of the ten trainable MLP stages. This adapts the geometry, feature matching, structure regularization and visible-surface constraints of the paper to deterministic inverse estimation. No claim of replicating reported dataset results is made.

## Current evaluation and repair

The retained independent phantom uses a projected instrument strip, dropout, spikes, spatial drift and descriptor decoys to exercise III and V-D. The focal-load case excites four overlapping local responses. Tool placement and bias are independent in this suite. The camera and mask boundary follows datasets/dataset.py and lib/geometry.py. The local radial modes are an author-designed reduction of IV-D.2 and models/NDP_base.py. The reference pools sampled targets in descriptor order for structure attention. Its robust normal-distance and descriptor fit is an inverse solver inspired by IV-C through IV-E. The independent first-hit renderer scores IV-E geometry and silhouette with additional synthetic material, strain and calibration checks. No clinical tolerance is inferred.

## Observability repair

The metric anchor and rank test in tests/observability.py are benchmark-specific identifiability checks for the scale ambiguity discussed in IV-C and VI and partial visibility in V-D. They operate on the same CT model, gated responses and first-hit geometry as the adapted operators. The material directions are preoperative unit coordinates already used by the generator. They contain no camera pose, phase, multiplier, correspondence or posterior load labels. Neither the reference estimator nor the controls use the added directions. Ground-truth interpolation is confined to phantom validation and scoring.
