# Role A validation

## Scope and integration

The CPU task exercises an inference-time adaptation of the pinned sparse-contour model. The clone has actual 3D ML and evaluation code. The geometry-aware and dose-conditioning stages can run directly at phantom scale without foundation weights, patient files or training. See PROVENANCE.md for the mapping, implementation differences and source notice.

The solver extends two upstream files. The grader checks the frozen source bytes, instantiates the upstream head and attention in the parent, and requests only features, residual logits and paired fields from a separate worker. The worker gets CT and marks plus the outputs of the preceding fixed operations. Its returns cross the process boundary as numeric arrays. The parent computes all dose values and scores independently. The upstream normalized masked prototypes determine coarse scores, the Sobel and Gaussian edge maps inform the correction, and final target and organ probabilities modulate both feature scales. The verifier reuses upstream D95 and homogeneity calculations. A different top-level predictor cannot replace those calls. This separation is for correctness and does not provide a security sandbox against a hostile process running as root.

Each suite has 192 independent 16×36×36 anisotropic HU volumes. A lobulated 3D target and curving tubular avoidance structure vary in proximity, orientation and curvature. The rendering adds smooth bias, soft-tissue texture, unrelated contrast mimics, air and dense inclusions, partial volume blur, streaks and acquisition noise. The watershed uses CT only. Seeds are interior strokes, including slices with no annotations. The two-scale spread is a fixed prediction surrogate. No claim of beam deliverability, clinical efficacy or reproduction of the training experiment is made.

Regimes in index order cover moderate clutter, high noise, low target contrast, weak organ contrast, blurred contact, strong lobulation with sparse marks, sharp organ bending, coherent streaks, noisy sparse slices, strong spatial drift, multiple decoys, and combined contact and artifacts. All costs are dimensionless. Each regime has 16 cases and a separate ceiling on every cost. An additional case gate checks strokes, global hot spots, organ mean, target D95 and dose ordering.

## Reference

The reference fits a smooth background with robust regression, suppresses high-contrast halos, estimates local plateaus and recovers connected tissue with a separate tubular continuity prior. The embedding feeds the actual frozen centroid operator. Geometric support and semantic edge strength affect residual logits. The second stage estimates a noise-dependent uncertainty band and optimizes gated fields using the Gaussian and trilinear adjoints, projected acceleration and different penalties on cold, hot, organ and spill regions. No optimization depends on secret masks.

The first independent pilot (8069271) passed but had only 13.8% pooled cold headroom. It became development evidence. A wider uncertainty band in noisy cases improved coverage. The final stress seed 71593163 was reserved until after this change. Development uses 47382. After observing the stress scores we tightened only the worst organ exposure ceiling from 0.248 to 0.240 and repeated the validation. The reference was unchanged after first seeing that suite. The private check script changes only the seed for the stress run and redirects the test wrapper to that copy. Identical per-suite digests cover the regime means and case safety extrema. Trials use fresh containers with no network, two CPUs, four thread limits of two, 3 GiB memory and no GPU.

## Mechanical results

| Trial | Reward | Grader seconds | Wall s including setup | Cgroup peak MiB | Score and safety digest |
|---|---:|---:|---:|---:|---|
| dev1 | 1.0 | 65.83 | 76 | 778.24 | b63e6ed260eba01e479327f834e8583ec4cd6348b6a68784b20b59d1a5e4e923 |
| dev2 | 1.0 | 46.15 | 55 | 777.68 | b63e6ed260eba01e479327f834e8583ec4cd6348b6a68784b20b59d1a5e4e923 |
| fresh1 | 1.0 | 72.62 | 76 | 778.43 | 23faf7199f8449e1f7b68ed2f4f1abcaf7df5e3d00a0c25d33c76317c89d7e63 |
| fresh2 | 1.0 | 54.07 | 57 | 775.60 | 23faf7199f8449e1f7b68ed2f4f1abcaf7df5e3d00a0c25d33c76317c89d7e63 |

The 600 s verifier allows 7.89× the slowest complete run. Public smoke passed. Harbor 0.28.0 parsed the task. Execution was by Docker, without a live frontier agent trial.

Headroom is 100 × (1 − cost / ceiling). Worst values are maxima over the 12 regime means, computed independently per axis.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin | Strong |
|---|---|---:|---:|---:|---:|---:|---:|
| Pooled | Structure | 0.073 | 0.0589491 | 19.25% | 0.0609560 | 16.50% | 0.0649348 |
| Pooled | Cold | 0.035 | 0.0278088 | 20.55% | 0.0291450 | 16.73% | 0.0545812 |
| Pooled | Hot / HI | 0.0318 | 0.0255175 | 19.76% | 0.0258724 | 18.64% | 0.0453937 |
| Pooled | Organ | 0.151 | 0.1200795 | 20.48% | 0.1163079 | 22.97% | 0.1005141 |
| Pooled | Spill | 0.67 | 0.5362229 | 19.97% | 0.5400308 | 19.40% | 0.4366254 |
| Worst | Structure | 0.101 | 0.0824874 | 18.33% | 0.0858435 | 15.01% | 0.0968017 |
| Worst | Cold | 0.051 | 0.0394255 | 22.70% | 0.0395574 | 22.44% | 0.0727805 |
| Worst | Hot / HI | 0.038 | 0.0304714 | 19.81% | 0.0292252 | 23.09% | 0.0500781 |
| Worst | Organ | 0.24 | 0.2021150 | 15.79% | 0.1834855 | 23.55% | 0.1822662 |
| Worst | Spill | 0.725 | 0.5808908 | 19.88% | 0.5917682 | 18.38% | 0.4658356 |

Case safeguards are absolute vetoes. Margins below are signed distances to the boundary in prescription units. Discrete checks have no fractional slack.

| Gate | Dev | Fresh | Dev reserve | Fresh reserve |
|---|---:|---:|---:|---:|
| Maximum ≤ 1.30 | 1.0699759 | 1.0651150 | 0.2300241 | 0.2348850 |
| Organ mean ≤ 0.125 | 0.0929154 | 0.0851863 | 0.0320846 | 0.0398137 |
| D95 ≥ 0.745 | 0.9064988 | 0.8928187 | 0.1614988 | 0.1478187 |
| T mean minus O mean > 0 | 0.9081326 | 0.9154598 | 0.9081326 | 0.9154598 |
| Mark conflicts | 0 | 0 | exact | exact |
| Schema or operator violations | 0 | 0 | exact | exact |
| Passed regimes | 12/12 | 12/12 | all | all |

## Controls

| Control | Reward | Evidence |
|---|---:|---|
| nop | 0.0 | Starter encode is unimplemented |
| standalone_bypass | 0.0 | A complete separate predictor passes its own smoke, but the actual extension remains untouched |
| decoupled_or_static | 0.0 | Robust completion plus fixed morphological expansion and a smoothed wide field violates the case safety gate |
| strong_competent_baseline | 0.0 | All case constraints pass. Pooled cold and hot costs fail. Cold fails in 8 regimes and hot in all 12 |

The strong control uses iteratively reweighted quadratic bias fitting, two denoising scales, adaptive seed statistics, 3D seeded propagation, physical support bounds, edge-modulated spatial posterior updates and a 34-step accelerated constrained inverse with both exact interpolation and Gaussian adjoints. It spares organs and background well, while losing coverage and uniformity. Both limits fail together in zero-based regimes 1, 2, 4, 5, 7, 9, 10 and 11. See the four control logs and a-controls/ for executable evidence. These controls establish discrimination against the tested methods only.
