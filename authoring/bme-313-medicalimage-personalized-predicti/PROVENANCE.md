# Private grounding

Ray Zirui Zhang, Ivan Ezhov, Michał Balcerak, Andy Zhu, Benedikt Wiestler, Bjoern Menze and John S. Lowengrub (2025). Personalized predictions of Glioblastoma infiltration: Mathematical models, Physics-Informed Neural Networks and multimodal scans. Medical Image Analysis 101, 103423. DOI 10.1016/j.media.2024.103423.
The linked manuscript https://arxiv.org/pdf/2311.16536.pdf is v3 dated 16 Aug 2024. The journal year follows the published citation in the repository. Its Data Availability statement points to https://github.com/rayzhangzirui/pinn at which the prefetched checkout has HEAD 41e2eeb3a2908880443260b05837cc4ec8c25949. No license file in the snapshot. Review redistribution separately. Links here target the original local artifacts.

| Manuscript | Source and scope |
|---|---|
| §2.1.1 (1–2) and Gaussian seed | glioma.py PDE.pde3d lines 56–84 and ic/ot 339–353. Use DW equal to time-integrated white diffusion, M=1. Tissue maps already encode the 10-fold lower grey diffusion implied by Dw=10Dg, avoiding the inconsistent printed P expansion. |
| §2.1.2 (3–4), §2.1.3 (5–7), §2.3 (11–12) | glioma.py PDE.pde3d, getres, losses.py resloss. Follow the actual phi*u_t residual and phi-weighted reaction, physical mm coordinates with L=1, time normalized to imaging. Geometry supplied as in DataSet.py, no need to solve (4). Replace tape gradients by voxel pair directional differences in the same product rule, zero outer flux. |
| §2.1.4 (8–9), §2.3 (15–19) | losses.py sigmoid_binarize, smoothheaviside, phimse, segmseloss, dice, fseg1loss/fseg2loss, fpetmseloss and relusqr. Retain array versions of segmentation, overlap and tracer losses. Add scanner effects motivated by App G, Fig G.22. |
| §2.2 (10), App E | script_exact_solver.py demonstrates the radial reduction and Neumann boundary. The full radius search and preprocessing are not shipped there. No claim to reuse those. |
| §2.3 (13–14,19), App A–B | glioma.py solve, nn.py, pinn.py solve_with_TFoptimizer/solve_with_ScipyOptimizer implement the training path. Excluded. Fig 7 reports 37.9 + 4.5 minutes per patient, TensorFlow absent in base image. Use deterministic grid inference with the residual as a hard constraint instead. |
| §3.1 Figs 3–4, App C, F, H | Use the paper's preferred finite-difference prediction with subject-specific parameters at normalized times, synthetic correlated perturbations and latent cutoffs. New 3D discretization and inverse solver, no private scans or checkpoints. |
| §3.2, App D and G | Dice and low-density extent are synthetic endpoints. The 1% contour is a surrogate, no recurrence or treatment recommendation. Ring voids and partial volume challenge the linear tracer assumption. |

## Repair audit

The three symlinks resolve to the artifacts specified in seed_spec.json. The read-only checkout matches the recorded revision. In glioma.py the array adapter keeps the residual algebra from lines 74–83, with spatial derivatives supplied by the caller. The initializer uses the same squared distance and amplitude as the nested function at line 339. In losses.py the retained operations correspond to lines 19–27, 39–50, 56–71, 93–95, 251–255 and 270–274. The two segmentation methods optimize the final visible-density cutoffs in addition to selecting a starting scale. The threshold ranges match §2.3 and the initialization convention is also visible in options.py line 24.

The per-patient power-law suppression is a benchmark extension motivated by the ring-like tracer distributions in Appendix G. The phantom masks, discrete conductances, blur and censoring distributions, missing samples, constrained numerical inverse fit, conditional noise calibration and quantitative ceilings are benchmark choices. The upstream code does not implement the new scanner model or its censored likelihood. The earlier and prospective frames are normalized simulation times, with no claims about elapsed days, dose or clinical safety.

## Second repair

Rechecked the prefetched text against sections 2.1–2.3, 3.1–3.3, Appendix C and Appendix G, and verified HEAD again. The array operators and their file mapping above are unchanged. The structural component of the joint fit now uses contaminated Bernoulli deviance for each observed label with an analytic derivative. A projected gain update respects the Euclidean gradient bound, with the remaining free variables re-solved conditionally. These are benchmark-specific inference choices. The official squared sigmoid losses still enter both scale selection and final cutoff estimation. The fixed time increment, tissue-weighted faces and discrete time horizons have not changed.
