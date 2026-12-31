# Source record (private)

Rohit Jena, Pratik Chaudhari and James C. Gee, “Adaptive Riemannian optimization for multi-scale diffeomorphic matching”, Nature Communications (2026), DOI 10.1038/s41467-026-72508-3 (citation metadata from seed). Local full text is the authors’ “FireANTs: Adaptive Riemannian Optimization for Multi-Scale Diffeomorphic Matching”, arXiv:2404.01249v5, March 2026, https://arxiv.org/pdf/2404.01249.pdf. Equation numbering below follows this 55-page text.
Official source https://github.com/rohitrango/fireants at 9bd0b322f23a7aa8007f01530003367fcacaef38, checked against HEAD in the read-only linked tree. Paths below relative to fireants/.

| Paper | Upstream implementation | Benchmark |
|---|---|---|
| §4.1 (1), Algorithm 1 lines 10–13 | registration/greedy.py GreedyRegistration.optimize, interpolator/grid_sample.py torch_grid_sampler_3d, losses/cc.py forward_util and losses/lite_lncc_backend.py LiteLNCCLoss.forward, _ScaleGrad | CUDA volumetric interpolation and local correlation differential in the registration loop |
| §4.1.1 (2), §4.4 (7),(8), §4.4.1, Algorithm 1 lines 13–18 | registration/optimizers/adam.py WarpAdam.step, augment_jacobian and adam_update_fused_baseline, interpolator/grid_sample.py torch_warp_composer_3d | Reference uses adaptive updates in identity coordinates with right composition and clamped boundary |
| §4.5, Algorithm 1 lines 8–11,21–24 | registration/deformation/compositive.py CompositiveWarp.set_size, registration/optimizers/adam.py set_data_and_size, utils/imageutils.py downsample | resolution changes, trilinear field transfer and a level-local reset of optimizer moments |
| §4.4.2 two-sided inverse criterion | utils/warputils.py and utils/imageutils.py compute_inverse_warp_displacement | post hoc inversion and two-order round-trip evaluation |
| §4.3.1 (3–5), Appendix E (12–16) | utils/imageutils.py scaling_and_squaring, registration/deformation/svf.py, WarpAdam.step normalization | phantom flow integration, bounded steps and discrete orientation checks. The sufficient small-step condition is not a global numerical guarantee |
| §§2.3–2.4, Fig 2–3, Appendices B.2 and B.3 | scripts/evaluate_metrics.py, scripts/hyperparameter_tuning/tune_empire10.py, registration/greedy.py | adaptation of correspondence, topology and anisotropic microscopy tests to controlled hydrogel deformation, not a reproduction of clinical outcomes |

Upstream root LICENSE is Apache 2.0. Vendored losses/lite_lncc_backend.py has no named copyright header. Preserve the root license, mark modifications, use its actual scale dispatch, gradient routing, loss and custom backward, replace its optional third-party fused extension with a native tensor backend. Other files with author-specific notices are study references for independent implementations, not redistributed. No patient data, weights or training. The task's operating limits and error thresholds are benchmark choices, not medical safety claims.

## Round 1 extension

The upstream revision and protected loss prefix are unchanged. The service now rectifies the native moving scan before each pyramid level and requests 14, 16 and 22 live updates. The bead tracks, color-dependent detector model, irreversible calibration calls, raw-localization and calibration metrics are benchmark additions. They are synthetic acquisition effects layered over the volumetric registration problem. The RK4 flow, analytic textures and CUDA verifier extend the preceding blind verifier. The private reference couples robust bead regression to the image-driven compositional optimizer. None of these additions is attributed to the paper's experiments.

## Round 2 extension

Rechecked the linked revision and the upstream scale dispatch, gradient routing and normalization in `fireants/losses/lite_lncc_backend.py`. The protected prefix is unchanged. The service evaluates it through a separate measurement instance at each step. The gel transport, progressive tracer stream, depth-dependent affine scanner, merged-spot contamination and genuine-link scoring are benchmark acquisition models. The physical strain and normalized cycle tests use synthetic ground truth. These are engineering targets with no clinical validation. The private reference projects coherent matrix slippage in material coordinates alongside a dense adaptive compositional update and inverse refinement. The acquisition and scoring code extends the archived Round 1 GPU verifier.
