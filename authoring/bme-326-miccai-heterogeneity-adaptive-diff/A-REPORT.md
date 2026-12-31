# Role A engineering report

## Scope and critical execution path

This task isolates one conditional inverse problem at an interior point of the paper's paired diffusion process. Its x0 is the ideal T2 image. A noisy observation of a latent intermediate is available, which limits comparisons to full source-only translation. The patient cohort, annotation model, trained U-Net and study performance are outside scope. See PROVENANCE.md for the citation and line mapping.

The fixed calibration uses the actual PET convolutional encoder, body and organ embeddings, FiLM transformation and sigmoid head. The evaluator runs this on every phantom and then calls the original Gaussian-product bridge sampler. The worker independently reconstructs the schedule and scale. It calls the submitted body of Diffusion.correct_source, passes that estimate to MedicalRunner.predict and runs the original compute_pred_x0 on the returned standardized score. Eight upstream components match at syntax-tree level after trailing whitespace normalization in string literals. check_source.py reproduces the comparison and checks LICENSE byte for byte.

The verifier checks syntax trees outside the two allowed method bodies. It replaces those bodies with no-ops in the scoring process before compiling the locked engine. Only measurements, support and calibration inputs cross into the worker. It returns two images in non-pickled arrays. A separate entry point cannot replace the engine. This provides process separation for ordinary submissions, without claiming a security boundary against hostile root code.

The generator varies anatomy across head/neck, thorax, abdomen, pelvis and thighs. Twelve joint protocols vary shading, magnitude noise, PET exposure, resolution and residual shift, lesion size and avidity, and diffusion time. Each has 48 independent 96×96 phantoms. Both focal disease and metabolically active normal tissue occur within a slice. The public check uses one 24×24 fixture. The contract specifies orientation, support, blur and padding, mask definitions, timing, inclusivity and reduction order. There are no sequential decisions or ranking ties.

## Reference

The first stage fits log sensitivity robustly to peripheral tissue, debiases magnitude and shrinks overlapping cosine coefficients in mass-normalized coordinates. The second estimates conditional tissue mixtures using PET uptake, observed MR contrasts and spatial noise variance. It backprojects residuals through the MR point spread function, updates tissue probabilities with spatial coherence, then recovers texture and returns the endpoint residual. Stronger smoothing lowers source error but removes interfaces. Metabolic enhancement competes with specificity on hot normal tissue. No fitted model, downloaded artifact or random optimizer is used.

The eight-slice dependence check in probe.txt changes one input at a time. Replacing the predicted scale with uniform noise in forward sampling at fixed Gaussian draws shifts the intermediate by 0.02947 mean absolute intensity inside the body. For the reverse estimator, withholding the PET image changes lesion estimates by 0.16176 on average, substituting the raw source changes them by 0.03265 and flattening the scale changes them by 0.02320. These differences measure sensitivity only. The organ flags are nearly constant in this phantom family. Only seven development slices lack one of the four classes. Coarse body region and PET drive most of the modulation diversity. The probe toggles one organ channel separately to check its effect.

## Oracle margins

Headroom is 100 × (limit − observed) / limit. The peak is the largest protocol value on each axis, which can occur in different protocols. Seed 326 is the graded development suite. Seed 491731 was reserved for the independent check after fixing the solver and limits. Stress trials change only the seed in a temporary copy of the verifier. Both phantom and bridge noise draws change.

| Gate | Limit | Dev | Margin | Unseen | Margin |
|---|---:|---:|---:|---:|---:|
| mean Corrected source | 0.458 | 0.37643456 | 17.81% | 0.376021372 | 17.90% |
| mean T2 MSE | 0.00152 | 0.001254228 | 17.49% | 0.00125764892 | 17.26% |
| mean Interface | 0.0019 | 0.00156411446 | 17.68% | 0.00157281717 | 17.22% |
| mean Lesion MAE | 0.077 | 0.063801276 | 17.14% | 0.0647700415 | 15.88% |
| mean Normal hotspot MAE | 0.0377 | 0.0309201544 | 17.98% | 0.0303150006 | 19.59% |
| peak Corrected source | 0.53 | 0.429404568 | 18.98% | 0.43976683 | 17.03% |
| peak T2 MSE | 0.0018 | 0.00146312694 | 18.72% | 0.00149417386 | 16.99% |
| peak Interface | 0.00213 | 0.00173596743 | 18.50% | 0.00174744096 | 17.96% |
| peak Lesion MAE | 0.1138 | 0.0956548796 | 15.94% | 0.0948700509 | 16.63% |
| peak Normal hotspot MAE | 0.0434 | 0.0344541826 | 20.61% | 0.0335384891 | 22.72% |

All four oracle runs passed tensor shape, float32 CPU, finiteness, range, exterior zero tolerance, engine integrity, all 60 individual inequalities and all five pooled inequalities. These discrete checks have no percentage margin. All 12 protocol rows, means and maxima matched across consecutive runs per seed at the verifier's nine significant digits.

## Controls

| Control | Reward | Result |
|---|---:|---|
| nop | 0.0 | Missing first engine implementation |
| standalone_bypass | 0.0 | The extra reconstruction script leaves the first engine stub intact |
| decoupled_or_static | 0.0 | Raw source and fixed Gaussian inverse, all five pooled failures |
| strong_competent_baseline | 0.0 | Source, T2 and interface pooled failures, at least two individual failures in 11 protocols |

The strong solver fits a quadratic log receive field by robust mixture EM with boundary calibration. It applies range-weighted bilateral filtering, variance-weighted multiscale likelihoods, a PET prior with hot-tissue outlier handling, iterated Potts smoothing, partial-volume blur and residual texture correction. It uses the full API and passes both pooled focal errors. Neither numerical control fails on format. Detailed per-protocol rows are in the named run logs alongside this report.

| Control | Reduction | Source | T2 | Interface | Lesion | Hotspot |
|---|---|---:|---:|---:|---:|---:|
| decoupled_or_static | mean | 5.99423096 | 0.00644795571 | 0.00426235833 | 0.101622333 | 0.0941362214 |
| decoupled_or_static | peak | 8.95858983 | 0.00841785588 | 0.00480086243 | 0.119820078 | 0.110935662 |
| strong_competent_baseline | mean | 0.615887791 | 0.00164729675 | 0.00252022717 | 0.0683374225 | 0.0323849392 |
| strong_competent_baseline | peak | 0.729610643 | 0.0019786527 | 0.00282393708 | 0.110325288 | 0.039592587 |

## Offline ARM64 measurements

Harbor 0.28.0 parsed the task configuration. The local ARM64 image was built with network disabled using the authorized base. The benchmark runs on CPU, with no GPU slot, driver access or VRAM allocation required. The trial script uses a new network-disabled, automatically removed container with two CPUs, all four thread limits set to two, a 3 GiB memory cap and no extra swap. Timings span test.sh including imports. Memory is the cgroup peak for the whole container.

| Trial | Seconds | Peak MiB | Reward |
|---|---:|---:|---:|
| dev1 | 33.334 | 983.10 | 1.0 |
| dev2 | 29.694 | 997.49 | 1.0 |
| blind1 | 33.875 | 1004.48 | 1.0 |
| blind2 | 27.207 | 976.37 | 1.0 |
| nop | 4.365 | 287.20 | 0.0 |
| standalone_bypass | 2.819 | 287.30 | 0.0 |
| decoupled_or_static | 17.961 | 970.04 | 0.0 |
| strong_competent_baseline | 45.759 | 952.73 | 0.0 |

The 600 s timeout is 17.71 times the slowest complete oracle verification. The private build, run and trial scripts reproduce these tests. The public handoff lists all starter hashes. There is no measured frontier-agent trial here. Control failures establish discrimination against those implementations only.
