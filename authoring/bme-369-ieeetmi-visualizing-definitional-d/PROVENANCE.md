# Private grounding

Maxime Di Folco, Gabriel Bernardino, Patrick Clarysse and Nicolas Duchateau. “Visualizing definitional divergence in high-dimensional data by manifold alignment: Application to 3D right ventricular strain computations.” IEEE Transactions on Medical Imaging, 2026, accepted version, DOI 10.1109/TMI.2026.3698240. Full text https://arxiv.org/pdf/2501.12178v2.pdf, 1 June 2026. The XX/2024 masthead is a placeholder. See the linked paper.txt and paper.pdf.

Official source https://github.com/maxdifolco/definitional_divergence at fcd08793a9761cd37ce86710bf7ad238ad276a62 verified with git rev-parse HEAD. Only read the linked checkout. No B/C reports present.

| Paper | Checkout under src | Execution and distinctions |
|---|---|---|
| II-A.1, Eq. 1, App. A Eqs. 4–6 | LearningTools/diffusionMaps.m and LearningTools/MML.m | Gaussian within-view affinity, cosine inter-view affinities on corresponding subjects, joint normalized symmetric eigensystem. Use implementation conventions including the factor 3 in bandwidth, 2 in Gaussian denominator, normalized dense blocks (no explicit kM truncation), and eigenvalue-weighted coordinates. |
| II-A.2, Appendix B, Fig. 10 | getGaussianDistrib.m, LearningTools/PCA.m, generateSimpleGaussianDistrib.m | Per-subject rank M−1 empirical Gaussian. Retain PCA, use deterministic sign-balanced normal draws. Last file is illustration only. |
| II-A.2, III-A, Fig. 1 | divergenceNdesc.m, LearningTools/Regression/interpolateMulti.m and MINEXACT_Bermanis_ACHA_2013_ALGO_03.m | Leave subject out of the reference decoder, fit successive Gaussian ridge residuals and take the sample standard deviation of 100 decoded draws per site. Fix file/function mismatches, quiet output, rename anonymous helpers, adapt latent size to cohort. |
| II-B.1–4, Eqs. 2–3, III-C/D/F/G | No raw RV mesh or tracking code in this checkout. II-B points to a different project for mesh processing. The interface is IN.data in MML.m and divergenceNdesc.m. | New paired synthetic ED/ES RV surfaces substitute for the private tracked meshes. Use tangent metric change and directional contractions on triangular elements. Compare projected long axis, alternative oblique and circumferential views. No radial strain, clinical decisions, PLS fit, or claim to replicate the hospital data. |
| III-B/E, Figs. 3 and 7 | COIL100_noisy_exp.m | Confirms descriptor order, alignment invocation and channel-specific decoding. Exclude RGB demo and assets. Direct field spread is not the target. |

III-A uses 100 controls with k=10, mu=1. III-C injects local noise across eight zones. III-D/G compare two or three views and report apical/valvular and free wall differences. IV notes the need for point correspondence and re-estimation with a changed population. Refit every cohort. No physical safety threshold for intervention is given. The simulated projection inverse problem and geometric validity tests are benchmark extensions upstream of this study's measurement endpoint.
