# Private grounding

Wensi Wu, Matthew Daemer, Jeffrey A. Weiss, Alison M. Pouch, Matthew A. Jolley. A Geometric Feature Tracking Approach for Noninvasive Patient-Specific Estimation of Leaflet Strain from 3D Images of Heart Valves. Annals of Biomedical Engineering (2026). DOI 10.1007/s10439-026-04273-9. Publication details from the seed and repository README. Read the supplied 26-page manuscript (arXiv 2510.06578v2, https://arxiv.org/pdf/2510.06578.pdf). The local title spelling differs slightly from the journal citation.

Official repository https://github.com/ww382/feature-tracking-informed-valve-strain at b8a8f4ac3209918d7a36b9d46e3b6568a22e9293 (checked HEAD), Apache 2.0. The three links here point to the read-only prefetched sources. No patient files redistributed.

| Paper | Source and benchmark scope |
|---|---|
| §2.1 and Fig 1A | pipeline_steps/resample_points.py, center_mesh.py, rotate_mesh.py, align_mean_shape.py and surface_mesh_analysis/mesh_utils.py. The task starts after orientation, segmentation and reference meshing. |
| §2.2.1–2.2.2 Eqs 1–10 | surface_mesh_analysis/dw_cpd_registration.py expectation implements Eqs 7–8 and statistics for Eq 9. pipeline_steps/leaflet_registration.py registration configures the external pycpd optimizer for Eqs 1–6,9–10. Here the real expectation is retained in registration.py with an array constructor, stable column scaling and local patch extraction. No external optimizer. Estimating the nonrigid transform is the challenge. |
| §2.3.1 Fig 1B | pipeline_steps/leaflet_registration.py registers the common template to MD and MS. We start with the template already fitted to MD and estimate the MS map on the same connectivity. |
| §2.3.1 Eqs 14–23 | surface_mesh_analysis/shell_strain.py shape functions, quadrature, tangent Jacobians, normal, area ratio, basis and Green–Lagrange tensor, nodal averaging and in_plane_principal_strains. Retained for adjudication. |
| §2.2.3 Eqs 11–13, §3.1 Figs 2–3, §3.3 | Shape distance and strain verification motivate separate geometry, material and nodal strain errors. No FEBio truth or MSD/HD95 evaluation code in clone. Analytic kinematic phantoms replace FE truth and allow normal and material errors at known correspondences. |
| §2.3.2 Eq 24 and §§3.4–3.6,4.3 | PCA not implemented here. HLHS tricuspid (11), pediatric mitral (10) and adult mitral (10) examples inform size, billow, tether, contraction and fold variation. Coaptation visibility, dropout and edge self-penetration motivate obscuration and signed area checks. Negative areal strain is allowed. No diagnostic cutoffs inferred. |

Independent noisy candidate tracks, anisotropic imaging error, sparse landmarks and local cloud access are benchmark extensions. This is a synthetic inverse problem, not cohort reproduction or surgical prediction.
