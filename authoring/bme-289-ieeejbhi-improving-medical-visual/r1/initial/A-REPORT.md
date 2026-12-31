# Role A verification record

## Scope and engineering fit

This CPU task isolates pathology observation grounding and prediction of patch covariance from the paired vision and report work. The original language and image backbones are replaced by structured sentence descriptors and small log-attenuation difference images. This enables deterministic inference without clinical records, external tokenizers, proprietary weights, or convergence-dependent scoring. It is a reduced inference benchmark. It does not demonstrate full training, clinical utility or actual performance of a frontier agent. See PROVENANCE.md for the source trace.

Each regime has two sites. Each site has 128 paired calibration studies without masks, 256 report-only held-out studies and 256 paired stress studies. The verifier synthesizes focal and band-like projection changes, systematic per-lung distortion, gain, magnification, independent respiratory offsets, curved rib residuals, smooth subtraction bias, mottle, unreported findings and occasional line artifacts. IDs 0–11 respectively emphasize mixed residuals, strong misregistration, rib motion, noisy acquisition, strong bias, distractors, narrow bands, localization variability, minification, line artifacts, compounded gain drift, and compounded motion plus clutter.

The reference uses gated assignment, robust local polynomial registration and iterative elliptical moment estimation to calibrate both branches. It forecasts report-only spatial proxies and uses spectral rib regression, local nuisance projection, spatial search and a robust regularized nonlinear fit for the paired cohort. A support estimate combines signal and prior consistency. Projected keys and queries encode detector footprints. Detector-ordered visual embeddings compete with the empty slot for each report sentence. The task couples localization to attenuation estimation and to the support error in both directions.

The pinned source supplies the spatial multihead attention, batched sentence-to-visual attention and upper-triangle covariance operators in the two edited modules. The parent reads hash-verified source prefixes and invokes these on all returned features. It constructs spatial evidence, assessed support and reconstructed attenuation itself. Calibration images, report rows and probe images cross a pipe into the worker, which returns fixed-size floating arrays. Report-only output precedes access to the disjoint paired cohort. This separation and prefix check protect the ordinary grading path. The shared root container is not a security boundary against malicious submissions.

## Frozen runs

The authorized imaging base was built with the requested dev tag. The private run and trial scripts record Docker flags and mounting conventions. All runs used isolated containers with no network, two CPUs, thread caps of two, a 3 GiB memory and swap ceiling and no GPU. GPU reservation would add no benefit for these grids. The full pass has 24 sites, 6144 held-out projections and 6144 paired projections. The public example is a single shape fixture. Timing is informational. The only time limits are the documented generous timeouts.

Development seed 398. Independent seed 1537520674 was drawn after freezing the solver and limits. The stress check replaced only the root seed in a temporary verifier. Site two adds 10007. A prior pilot informed calibration and is excluded from these four runs. The earlier baseline missed too few regimes, so the final benchmark increases orientation and size variability and low-frequency subtraction bias, and measures individual conditional contrast as well as combined field fidelity.

| Suite | Repeat | Reward | Elapsed s | Peak bytes |
|---|---:|---:|---:|---:|
| Development | 1 | 1.0 | 36 | 1348141056 |
| Development | 2 | 1.0 | 42 | 1343623168 |
| Fresh | 1 | 1.0 | 38 | 1369079808 |
| Fresh | 2 | 1.0 | 40 | 1462833152 |

Identical unrounded metrics JSON hashes within each pair give ed6d5ca474abc86070b039c349bd87e5b27066c48b256d793ce97ae1652b9ece for development and d5d530e2d5bfdc49b88a3f282f960a5cc7ed91b56c0d50cbb07e90488c9fbdbc for fresh. Peak is cgroup memory.peak, including the worker and grader. Slowest observed full verify leaves 14.3× against 600 s.

## Quantitative gates

Headroom is 100 × (limit − observed) / limit for each upper bound. Worst is the maximum of the twelve regime means separately for each axis. The table reports the first of each identical pair.

| Gate | Axis | Limit | Development | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Covariance | 0.315 | 0.2550451 | 19.03% | 0.2565254 | 18.56% |
| Pooled | Miss | 0.265 | 0.2160819 | 18.46% | 0.2183122 | 17.62% |
| Pooled | False | 0.388 | 0.3048378 | 21.43% | 0.3197000 | 17.60% |
| Pooled | Field | 0.460 | 0.3721914 | 19.09% | 0.3736841 | 18.76% |
| Pooled | Spatial | 0.195 | 0.1568180 | 19.58% | 0.1584047 | 18.77% |
| Pooled | Contrast | 0.395 | 0.3183046 | 19.42% | 0.3227259 | 18.30% |
| Worst | Covariance | 0.345 | 0.2836116 | 17.79% | 0.2884280 | 16.40% |
| Worst | Miss | 0.335 | 0.2728696 | 18.55% | 0.2641938 | 21.14% |
| Worst | False | 0.490 | 0.3998816 | 18.39% | 0.3960906 | 19.17% |
| Worst | Field | 0.540 | 0.4468121 | 17.26% | 0.4447668 | 17.64% |
| Worst | Spatial | 0.236 | 0.1965224 | 16.73% | 0.1810209 | 23.30% |
| Worst | Contrast | 0.480 | 0.3939447 | 17.93% | 0.3728565 | 22.32% |

All four oracle runs satisfy every hard gate. The allowable violation count is zero for frozen reader integrity, finite arrays and shapes, mass and pixel bounds, normalization and complete site coverage. Each run had 24/24 sites and 12/12 regimes, with zero violations. A percentage margin is undefined for these binary gates.

## Wrong controls

The standalone implementation solves into an independent directory and runs its smoke test successfully, leaving the actual workspace unchanged. The static control uses the full calibration but never interrogates the test image. The strong control shares the complete oracle calibration, covariance prediction, rib regression and output representation. Its independent localization uses three-scale oriented high-pass matched filters, noise and amplitude uncertainty, position priors, quadratic subpixel refinement, gain shrinkage and soft no-match odds. It is scored through the identical frozen reader.

| Control | Reward | Elapsed s | Pooled failures or stop | Regimes over any cap | Regimes over ≥2 caps |
|---|---:|---:|---|---:|---:|
| nop | 0.0 | 3 | Untouched forecast entry point | — | — |
| standalone_bypass | 0.0 | 3 | Untouched forecast entry point | — | — |
| decoupled_or_static | 0.0 | 26 | False, Field, Spatial, Contrast | 12 | 12 |
| strong_competent_baseline | 0.0 | 28 | Miss, Field, Spatial, Contrast | 7 | 5 |

| Control or strong regime | Covariance | Miss | False | Field | Spatial | Contrast | Caps exceeded |
|---|---:|---:|---:|---:|---:|---:|---|
| Static pooled | 0.255045 | 0.250000 | 0.750001 | 0.749099 | 0.360815 | 0.645011 | False, Field, Spatial, Contrast |
| Strong pooled | 0.255045 | 0.292619 | 0.253357 | 0.476503 | 0.242742 | 0.483805 | Miss, Field, Spatial, Contrast |
| 0 | 0.257457 | 0.273998 | 0.239268 | 0.449236 | 0.236403 | 0.468450 | Spatial |
| 1 | 0.258563 | 0.264168 | 0.244025 | 0.461986 | 0.235171 | 0.467500 | — |
| 2 | 0.246845 | 0.267647 | 0.238350 | 0.449340 | 0.226137 | 0.453736 | — |
| 3 | 0.245792 | 0.203976 | 0.215149 | 0.400528 | 0.204970 | 0.402452 | — |
| 4 | 0.235597 | 0.393938 | 0.255810 | 0.572517 | 0.270014 | 0.605742 | Miss, Field, Spatial, Contrast |
| 5 | 0.252104 | 0.300931 | 0.264408 | 0.475995 | 0.247964 | 0.491394 | Spatial, Contrast |
| 6 | 0.283612 | 0.255223 | 0.254193 | 0.479882 | 0.256630 | 0.458143 | Spatial |
| 7 | 0.250952 | 0.323662 | 0.204888 | 0.466786 | 0.226486 | 0.438398 | — |
| 8 | 0.260948 | 0.240393 | 0.232507 | 0.438932 | 0.231883 | 0.436331 | — |
| 9 | 0.251083 | 0.274372 | 0.270848 | 0.472349 | 0.238422 | 0.491909 | Spatial, Contrast |
| 10 | 0.260897 | 0.311354 | 0.300889 | 0.489465 | 0.249822 | 0.499920 | Spatial, Contrast |
| 11 | 0.256691 | 0.401765 | 0.319943 | 0.561021 | 0.288997 | 0.591681 | Miss, Field, Spatial, Contrast |

The status count conservatively includes only regimes where the strong control exceeds two or more separate worst-regime ceilings. The dev1, dev2, unseen1, unseen2 and control logs retain the individual measurements. The public handoff records the immutable file hashes.
