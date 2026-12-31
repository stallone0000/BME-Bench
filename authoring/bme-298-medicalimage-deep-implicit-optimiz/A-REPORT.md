# Role A engineering report

## Fit and scope

The paper supplies a feature-based iterative registration layer with implicit differentiation. The pinned implementation provides a working free-form solver, Gaussian filters and a pure tensor sampler in addition to its optional accelerator-specific backend. See PROVENANCE.md for source ranges. This task transfers that mechanism to synthetic paired complex cardiac MR, with no patient downloads, weights, stochastic training, licensed software or external services. The seed's imaging base is retained. CPU execution avoids an unnecessary GPU reservation.

The benchmark asks for dense descriptors of systolic myocardium and the reference tag acquisition. Wall thickening, regional dysfunction, varying torsion, periodic ambiguity, spatial phase offsets, attenuation, interfering moving tissue and mistracked points are coupled. PROTOCOLS in tests/phantom.py varies translation, twist, radial slope, pitch, noise, dropout width, focal response and outlier count across 12 regimes. Every group contains six different pairs with stratified angular placement of focal motion relative to signal dropout. The development seed is 1729. A separate seed 7305218 changes anatomy, motion, calibration, acquisition noise and point observations under the same protocols. Neither input to the feature worker contains ground truth or regime labels.

The initial pilot used a separate error over the attenuated sector. Its headroom exceeded 28% on an independent pilot run. The final task instead scores local area ratio error over the interior and keeps dark tissue in the wall, area and strain checks. The published regime limits apply to each group. The tag metric excludes the dark sector. A whole-cycle error can score well on tag phase, and a constant field can minimize roughness while missing strain. Pixelwise physical guards apply even when all average losses pass.

## Execution path

The editable feature module contains the cleaned large-kernel residual encoder and a two-level entry point. The verifier compares SHA-256 digests of the solver sources and requires a changed encoder file. A worker transmits only numeric feature arrays to the main process. The main process independently computes each graded warp through the adapted upstream multi_scale_warp_solver, separable_filtering, IFTLayer and bilinear_grid_sampling. Every case has two multiscale solves of 10+8 iterations. Between them, the outer point loss updates linear channel readouts through the implicit feature VJP. The tests are in the same container under Harbor's normal trust model. The process boundary supports grading integrity. It offers no OS sandbox.

The reference infers material coordinates with angular and transmural modes. Short-distance phase differences and robust sparse anchors constrain the cycle ambiguity. Circular residual fits refine the reference-corrected observations with spatially varying confidence. Both sets of coordinate descriptors enter the two resolution levels. The oracle has no access to generator fields. As a check, a-controls/check.py verifies the sampler and its grid derivative against native interpolation, zero truth errors and valid reference fields. In evidence/path.log both fixed and moving feature gradients were nonzero at both scales. Removing the feature update changed the final warp by up to 0.00166 pixels in the wall on the probe. The contribution is small for the reference coordinate descriptors. The submitted feature tensors alone are never graded as displacements.

## Reproduction

Run ./run build then ./trial oracle dev 1 from this directory. The fresh option substitutes the seed in a temporary test copy. The four control names replace oracle. Each run uses an ephemeral offline container with a 3 GiB hard memory limit, no extra swap, two CPUs and all four thread environment settings at two. The worker and evaluator each use a single PyTorch thread. Raw final measurements are in evidence/. The public image contains only the solver, encoder, contract and one interface fixture. No B or C report existed at intake.

## Oracle measurements

Headroom on the five loss axes is 100 × (limit − observation) / limit. Worst means the maximum of the twelve regime means, taken separately per column. Each suite has 72 pairs. All comparisons use unrounded values.

| Lock | Axis | Limit | Dev | Dev margin | Fresh | Fresh margin |
| --- | --- | --- | --- | --- | --- | --- |
| pooled | Wall TRE | 0.229 | 0.187104 | 18.30% | 0.180609 | 21.13% |
| pooled | Area change | 0.0265 | 0.021838 | 17.59% | 0.021809 | 17.70% |
| pooled | Strain | 0.044 | 0.035752 | 18.74% | 0.034726 | 21.08% |
| pooled | Tag mismatch | 0.083 | 0.067727 | 18.40% | 0.067296 | 18.92% |
| pooled | Roughness | 0.0375 | 0.030364 | 19.03% | 0.029791 | 20.56% |
| worst | Wall TRE | 0.279 | 0.229388 | 17.78% | 0.218516 | 21.68% |
| worst | Area change | 0.0307 | 0.025520 | 16.87% | 0.026092 | 15.01% |
| worst | Strain | 0.049 | 0.039770 | 18.84% | 0.040230 | 17.90% |
| worst | Tag mismatch | 0.09 | 0.072023 | 19.97% | 0.073639 | 18.18% |
| worst | Roughness | 0.0435 | 0.035282 | 18.89% | 0.035006 | 19.53% |

Discrete guards (every wall pixel and every pair)

| Guard | Bound | Dev | Fresh |
| --- | --- | --- | --- |
| Minimum det J | ≥ 0.39 | 0.496395 | 0.550721 |
| Maximum displacement | ≤ 17 px | 13.779153 | 13.594114 |
| Nonfinite outputs or physical violations | 0 | 0 | 0 |
| Feature schema and integrity | 72 passes | 72 | 72 |

Two consecutive clean containers per suite. The full vectors of regime means, pooled values and extrema matched exactly across repeats. Times include worker startup, feature transfer, registration and grading. Peak memory is the cgroup high-water mark.

| Run | Reward | Time (s) | 600 s factor | Peak MiB |
| --- | --- | --- | --- | --- |
| dev 1 | 1.0 | 20.711 | 29.0 | 682.44 |
| dev 2 | 1.0 | 16.558 | 36.2 | 682.47 |
| fresh 1 | 1.0 | 14.94 | 40.2 | 682.54 |
| fresh 2 | 1.0 | 23.989 | 25.0 | 682.73 |

## Controls on final development suite

| Control | Reward | Failure | Regimes failing ≥2 axes | Seconds | MiB |
| --- | --- | --- | --- | --- | --- |
| nop | 0.0 | unchanged encoder | n/a | 0.346 | 16.71 |
| standalone_bypass | 0.0 | unchanged encoder | n/a | 0.38 | 18.41 |
| decoupled_or_static | 0.0 | Wall TRE, Area change, Strain, Tag mismatch | 12 | 8.336 | 656.94 |
| strong_competent_baseline | 0.0 | Wall TRE, Area change, Strain, Tag mismatch, Roughness | 9 | 21.563 | 700.52 |

Regime values for the strong control. The static fit and the strong control both satisfied the physical guards.

| Regime | Wall TRE | Area change | Strain | Tag mismatch | Roughness | Exceeded |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.218826 | 0.046183 | 0.046729 | 0.088886 | 0.039344 | Area change |
| 1 | 0.240107 | 0.038964 | 0.046443 | 0.080711 | 0.035949 | Area change |
| 2 | 0.264578 | 0.043809 | 0.049907 | 0.086348 | 0.036773 | Area change, Strain |
| 3 | 0.282969 | 0.057630 | 0.054276 | 0.084194 | 0.045189 | Wall TRE, Area change, Strain, Roughness |
| 4 | 0.200136 | 0.042612 | 0.044008 | 0.086020 | 0.037167 | Area change |
| 5 | 0.258957 | 0.042523 | 0.049815 | 0.085959 | 0.035997 | Area change, Strain |
| 6 | 0.294065 | 0.053996 | 0.055766 | 0.082350 | 0.036439 | Wall TRE, Area change, Strain |
| 7 | 0.282549 | 0.047496 | 0.054013 | 0.096580 | 0.040375 | Wall TRE, Area change, Strain, Tag mismatch |
| 8 | 0.589993 | 0.053078 | 0.062873 | 0.115539 | 0.035192 | Wall TRE, Area change, Strain, Tag mismatch |
| 9 | 0.490423 | 0.092773 | 0.089142 | 0.137621 | 0.041401 | Wall TRE, Area change, Strain, Tag mismatch |
| 10 | 0.313831 | 0.041123 | 0.051243 | 0.086315 | 0.033092 | Wall TRE, Area change, Strain |
| 11 | 0.292172 | 0.055965 | 0.055412 | 0.086418 | 0.039863 | Wall TRE, Area change, Strain |
| Pooled | 0.310717 | 0.051346 | 0.054969 | 0.093079 | 0.038065 | Wall TRE, Area change, Strain, Tag mismatch, Roughness |

The two structural controls leave the required module untouched. The standalone program implements a full displacement estimator outside the entry point. The static control uses robust affine IRLS on sparse tracks. The strong control couples robust thin-plate spline initialization to three scales of demodulated complex signal fitting, reference phase correction, residual-dependent track and amplitude weights and a tensor cubic spline field with sparse bending regularization. Both numerical controls use the identical registration backend. These results measure discrimination against the tested implementations only. No frontier-agent trial was run.

