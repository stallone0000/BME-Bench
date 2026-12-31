# Source and scope

Zhenxi Zhang, Yitao Zhuang, Yao Pu, Peixin Yu, Zirong Li, Yan Xia, Hui Li, Bin Li, Fuchen Zheng and Ge Ren. *ScribbleDose: Scribble-Guided Dose Prediction in Radiotherapy*. MICCAI 2026 (venue per seed). Full text [arXiv:2605.11555v2](https://arxiv.org/pdf/2605.11555v2.pdf), 15 May 2026. No DOI supplied. The repository cites the preprint. Venue attribution follows the supplied catalog.

Official https://github.com/icherishxixixi/scribbledose at 8d41857c478d42b55a192b273579c76e8d4a0364, checked against local HEAD. Read-only upstream-repo, paper.pdf and paper.txt are symlinks. MIT notice retained verbatim in the private tests part of the task bundle. Keep the notice with the bundle and attach it to any separate source redistribution.

| Paper | Upstream implementation | Task |
|---|---|---|
| §2.1 Eqs. 1–2, Fig. 2a | model/DoseSCP/prototype.py PrototypeHead3D.forward | prototype.py, frozen identity projection, case-specific features, three scribble masks, normalized centroids as implemented |
| §2.1 Eqs. 3–4 | same file, prototype_compactness_loss and prototype_separation_loss, train_lightning.py training_step | training only, omitted. Source averages squared components and counts unordered pairs for separation |
| §2.1 Eq. 5 | utils/boundary_utils.py extract_prob_boundary, extract_supervoxel_boundary, gaussian_blur_3d, boundary_loss | boundary.py, Sobel and Gaussian soft prior as implemented, no exact EDT loss. Inference exposes both fields for refinement |
| §2.2 Eqs. 6–7, Fig. 2b | model/DoseSCP/dosesp.py forward lines 288–320, model/DoseSCP/rmt_module.py retention | guidance.py retains detached probabilities, positive gains, sigmoid, trilinear attention and multi-scale multiplication. Fixed spatial kernels and inferred activations replace trained backbone and decoder. Source detaches despite the joint gradient description |
| §2.2 Eq. 8 | utils/ptv_utils.py dose_ranking_loss and train_lightning.py lines 70–82 | source uses full-grid means of masked label dose and detached segmentation during training. Evaluation instead requires strict ordering of true ROI means of predicted dose |
| §§3.1–3.2 Tables 1–2, Fig. 3 | data_loader.py, utils/merge_scribble_supervoxel.py, evaluate.py compute_D_metrics, compute_HI and compute_CI | synthetic CT, slice-interior scribbles, oversegmentation, DVH percentiles from evaluate.py, coverage, homogeneity, sparing and conformity costs. No clinical data or reported score replication |

The paper uses GDP-HMM 2627/148/356, Adam 300 epochs on four A6000s. This benchmark isolates sparse-to-dense inference and structure-conditioned dose prediction on analytical phantoms. All numeric limits are benchmark choices, not medical advice or clinical validation.
