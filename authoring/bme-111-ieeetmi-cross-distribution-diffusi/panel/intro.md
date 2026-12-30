# Role A repair of paired CT reconstruction

The active independent verifier checks 12 two-epoch examinations and 355 mandatory conditions. The older 19-check audit covers a different revision. The independent scans, probes, equations, stage order, fixed assets and error definitions are unchanged. The candidate in panel/run14 passed all 355 original checks before any threshold edits. The release further improves section agreement and reduces variation between channel estimates. The three rows below compare its measurements against the original limits.

## Numerical repair

The original baseline fit left a persistent localized error at a blurred tissue boundary. It carried into the second epoch and largely canceled in the temporal metric. A short iteration pilot also failed on another high-blur scan. The solver now allows more iterations for the first rotation when h exceeds 0.18, where recovering high spatial frequencies is more ill-conditioned. It strengthens the section penalty only in the last continuation stage. The final channel estimate gives 70% weight to the baseline fit, which uses more views. The terminal prior can add small positive air values even on a clean phantom. The solver interpolates its two velocity branches at 0.65 and uses the same guidance for predicting the constrained terminal displacement. Complete detector replay measures the net effect on projection fidelity.

| Reported defect | Original | Repaired | Original ceiling | Repaired margin against original |
|---|---:|---:|---:|---:|
| 5/attenuation | 0.00114046396329 | 0.000830127663349 | 0.00102 | 18.615% |
| 5/section | 0.000929396918357 | 0.000312735428955 | 0.00075 | 58.302% |
| projection | 0.0063026534902 | 0.00565417288304 | 0.00715 | 20.921% |

The release tightens eight ceilings to keep the five pooled errors and their worst-exam limits competitive. The attenuation maximum and projection mean stay fixed. The original data, metrics and verifier logic remain intact. Margins use 100 × (1 − error / ceiling) on unrounded values. The summary tables give the pooled and worst-case margins across all examinations. The individual values make the maximum within each three-exam group independently checkable.

## Execution path

Each rotation uses two sparse fan-beam matrices, a drift-dependent three-bin response, two spectral transmissions, two causal reservoirs and additive channel bias. The solver imputes missing pulse flux, initializes the baseline with conjugate gradients, then optimizes a robust data term in material coordinates with spatial, sectional, temporal and calibration penalties. It differentiates the exposure history in reverse pulse order. The registered contrast scan receives committed baseline memory and offset estimates. No second-epoch information can change a first-epoch score.

The protected parent uses the source-derived FlowNet conditional and null branches and ICPlan velocity-to-score conversion on every update, including the 24 terminal images. All 96 outputs feed the following step or enter scoring. Local predictions in the solver leave the protected calls intact. A separate detector implementation in the verifier recursively replays clean and estimated exposures, including invalid bins. The worker receives only the current epoch and runs a copied pair of editable modules. The oracle installer reads only solution sources and the supplied starter.

Both starter and installed smoke tests passed. Across all 24 rotations, panel/check.log gives maximum errors of 4.27e−14 for inverse transmission, 5.07e−14 for readout, 9.10e−13 for the projected inner-product identity and 9.86e−9 for the central-difference check of the nonlinear pullback. These upper bounds are rounded upward. The contract specifies coordinates, ray precedence at grid ties, per-view padding, reflected response edges, pulse ordering, state boundaries, stage and probe order, locks, exact calibration averaging, inclusive comparisons and handling of tied maxima.
