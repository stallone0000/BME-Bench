# Role A engineering report

## Scope

T11_BHI, CPU. See PROVENANCE.md for primary-source evidence. The implementable subsystem is the vascular biomarker branch and the auxiliary regression problem in Table 4, extended upstream of scoring to paired arterial profile recovery. The study used already extracted vascular data. The two-pass acquisition and motion process are experimental phantoms introduced here. Neither the private cohort, a clinical classifier, treatment outcomes nor the reported risk F1 are reproduced.

## Execution chain

The generator creates oriented, randomly relabeled patient trees of 23–33 vessels, six respiratory blocks, tapered lumen radii, local thrombus casts and a patient contrast state with regional transit shifts. It renders lumen averages with a different point spread in each acquisition. Transient contrast loss acts on residual patent lumen. Streaks, gaps, spatially coherent drift and noisy wall measurements complicate registration. Occupancy, alignment and all reference indices remain in the verifier. Only raw observations are written to the worker input stream.

1. The fixed pipeline builds a directed NetworkX tree and executes the upstream line graph transform. Each vessel becomes one local node. The modified global message layer runs the original PyTorch forward body with single-graph packing, fixed identity projections, masked summation, ReLU, no dropout and residual summation. The cardiac reference and local transit states jointly set enhancement. Summed transit corrections remove a patient-level bolus offset and the residual adds regional deviations.
2. The participant extends the real fusion and score modules. Submitted offsets determine which delayed samples reach reconstruction. The reference estimates a block posterior from correlated radius residuals and robust contrast agreement, then uses the median under absolute loss. It estimates enhancement trends iteratively, suppresses outliers, harmonizes resolutions for transient rejection, searches compact profiles in observation space and performs robust amplitude refinement and local posterior averaging. No training or fixture-specific lookup.
3. The trusted parent executes the pinned original DFS kernels on each predicted field. A separate leaf-path implementation checks the same results and constructs targets. The volume integral uses the actual reference lumen area. Regional bias, threshold effects, distal masking and sparse boundary errors are therefore coupled. There is no scalar override. Prefix hashes, required edits to both modules and the fixed pipeline reject an uninstalled external answer. This checks integration. It provides no isolation against hostile code.
4. The public check is a single five-edge shape test. The test image is built from the authorized ARM64 base with no additional packages. Harbor parses the CPU and no-network settings. The evidence below comes from the exact image under Docker with 2 CPUs, thread caps of 2 and a 3 GiB cgroup ceiling. No Harbor agent trial or clinical validation was run.

The private check_source.py compares Python syntax trees of seven executable bodies to the pinned checkout. All seven match, including the global forward pass, graph conversion and both scores. Imports, the dense packing shim, constructor, markers and extensions are local. The input already has explicit maxima so the optional missing-attribute decorators were removed.

## Stress design and controls

The shipped suite covers 12 groups of 448 independent cases. The final stress check doubles that to 896 per group, with the same thresholds and equal weighting. In order the dominant effects are high enhancement with modest motion, weak bolus, motion with missing samples, frequent mixing, broad axial blur, weak wall landmarks with sparse short casts, high involvement, strong regional drift, simultaneous weak contrast and motion, central involvement with high noise, short peripheral casts, and threshold-adjacent peaks. Stress uses fresh random streams within these families.

Development seed 4150021. Early calibration exposed low individual index margins despite passing the reward gate. The final design increased sample count, refined shoulder resolution and peak recovery, and recalibrated regime bands. Calibration streams 90732168 and 863741509 are excluded from independent evidence. The next stress stream 587340216 exposed higher offset variance in group 6. I adjusted the offset ceiling to cover this dispersion and tightened the pooled index and worst missed-occupancy limits. Seed 314842960 then showed 9.6% margin on the central-heavy group’s index lock despite passing all locks. I separated its index allowance, reviewed the other high-variance bands and tightened the worst volume limit. The final independent holdout seed was 792631005. Use ./run.sh oracle 792631005 896 for this larger check. No regime labels, seeds, calibrated limits or ground truth are used by the reference. Reproduce with ./run.sh oracle SEED after building environment with the specified dev tag. The same script accepts each control name. It mounts read-only solution and control sources and makes ephemeral copies of the verifier for seed and replicate count substitution only. Thresholds are identical for the two reported suites.

The bypass installs a complete alternative entry point using both strong stages without editing the upstream modules. The static path uses one scan with median and Gaussian filters. The strong control uses scale-corrected block matching with robust wall and attenuation evidence, iterative trend correction, bilateral artifact suppression, two-kernel projected deconvolution with sparsity and roughness penalties, hysteresis and amplitude debiasing. The improved control is retained after tuning against volume underestimation. The controls measure discrimination against specific algorithms. Frontier model success remains unmeasured.


### Calibration history

The first reference used direct precision-weighted deficits. A tuned control approached it on volume, motivating cross-resolution consistency screening, morphology uncertainty and refined amplitudes. During task development, the simulator was adjusted to model less frequent repeat mixing in the same vessel and lower noise in area averages. The final score includes explicit boundary error and spill in truly patent cells. All final controls were rerun on the frozen scoring contract. No earlier control results are used to claim discrimination.

The 384-case-per-group pilot with seed 90732168 had only 7.9% margin on the sixth index ceiling. After the sample count and oracle refinement, seed 863741509 had 11.3% on group 8's index ceiling. The offset margin for group 6 on seed 587340216 was 12.3%. Those figures and the 9.6% result above are pre-revision observations. They are why the per-regime checks use wider bands for noisier indices. See blind.log, check2.log, stress1.log and fresh1.log in the calibration directory. These streams are calibration data. The two final release runs and two holdout runs below are separate executions of the locked version.

The final image also ran boundaries.py to verify exact and adjacent floating-point bin edges, the nonterminal equality exception, both coordinate directions and nonzero global calibration corrections. The starter and reference both passed the public smoke. See boundaries.log and source-proof.log. Full dev tag and build digest are in build.log.

Read the following columns as D for motion in stations, U for missed occupancy, S for spill, V for absolute volume error in mL, I for combined hierarchical index error and B for boundary error per station. The four occupancy and index errors are fractions.

## Deterministic verification

| Run | Seconds | cgroup peak MiB | Reward |
| --- | --- | --- | --- |
| release1 | 21.96 | 870.41 | 1.0 |
| release2 | 27.5 | 870.0 | 1.0 |
| holdout1 | 52.12 | 1356.9 | 1.0 |
| holdout2 | 53.0 | 1356.66 | 1.0 |

All 78 loss entries per suite are identical across repetitions. The 600 s limit is 11.32× the slowest recorded successful verification. No GPU allocation. The cgroup peak includes the verifier, worker and file cache.

| Pooled errors | D | U | S | V | I | B |
| --- | --- | --- | --- | --- | --- | --- |
| release1 | 0.08973822 | 0.00279552 | 0.00036246 | 0.07506051 | 0.02011876 | 0.00428762 |
| holdout1 | 0.09184346 | 0.00278315 | 0.00035318 | 0.07498730 | 0.01998777 | 0.00425491 |
| decoupled_or_static | 1.32179914 | 0.00470194 | 0.02524998 | 0.98393842 | 0.10597073 | 0.01438173 |
| strong_competent_baseline | 0.10399021 | 0.00330868 | 0.00054987 | 0.08090364 | 0.02819629 | 0.00616134 |
| limit | 0.11200000 | 0.00354000 | 0.00046200 | 0.09450000 | 0.02540000 | 0.00539000 |

Headroom is 100 × (1 − error / ceiling). The worst lock uses the minimum headroom over 12 regimes for each axis. Easier nonbinding groups can have substantially more room under a common safety ceiling.

| Margin | D | U | S | V | I | B |
| --- | --- | --- | --- | --- | --- | --- |
| release1 pooled | 19.88% | 21.03% | 21.54% | 20.57% | 20.79% | 20.45% |
| release1 tightest regime by axis | 23.82% | 19.51% | 19.18% | 18.54% | 23.01% | 19.83% |
| holdout1 pooled | 18.00% | 21.38% | 23.55% | 20.65% | 21.31% | 21.06% |
| holdout1 tightest regime by axis | 22.61% | 23.76% | 23.12% | 25.08% | 16.83% | 16.57% |

Each valid run met exact shape, finite range, physically feasible volume, group rigidity and source checks on 100% of cases. These are binary gates with zero violations allowed. The two independent graph index implementations agreed within 1e−12 for every submitted field.

## Negative controls

| Control | Reward | Failed locks |
| --- | --- | --- |
| nop | 0.0 | unchanged module gate |
| standalone_bypass | 0.0 | unchanged module gate |
| decoupled_or_static | 0.0 | pooled DUSVIB, 12 regimes |
| strong_competent_baseline | 0.0 | pooled SIB, 9 regimes |

The tuned baseline breached at least two ceilings together in 6 regimes, and at least one in 9. Per-regime failed axes follow. Exact per-regime loss vectors and binary violation matrices remain in the corresponding private logs.

| Regime | Oracle dev | Oracle stress | Static | Strong |
| --- | --- | --- | --- | --- |
| 1 | pass | pass | DSVIB | IB |
| 2 | pass | pass | DSVIB | IB |
| 3 | pass | pass | DSVIB | B |
| 4 | pass | pass | DSVIB | SIB |
| 5 | pass | pass | DUSVIB | pass |
| 6 | pass | pass | DSVIB | pass |
| 7 | pass | pass | DUSVIB | IB |
| 8 | pass | pass | DSVIB | B |
| 9 | pass | pass | DSVIB | SB |
| 10 | pass | pass | DUSVIB | IB |
| 11 | pass | pass | DSVIB | pass |
| 12 | pass | pass | DSVIB | B |

## Full oracle regime margins

| Suite and regime | D | U | S | V | I | B |
| --- | --- | --- | --- | --- | --- | --- |
| release1 1 | 87.82% | 72.45% | 76.57% | 79.88% | 37.44% | 23.11% |
| release1 2 | 77.69% | 38.53% | 56.00% | 48.41% | 24.95% | 19.83% |
| release1 3 | 56.99% | 55.25% | 55.74% | 65.10% | 38.93% | 20.96% |
| release1 4 | 82.57% | 67.28% | 19.18% | 74.30% | 27.87% | 22.13% |
| release1 5 | 81.11% | 31.99% | 43.28% | 47.74% | 23.01% | 20.35% |
| release1 6 | 23.82% | 71.54% | 56.01% | 72.89% | 36.37% | 22.21% |
| release1 7 | 79.99% | 30.95% | 50.45% | 47.39% | 31.75% | 21.21% |
| release1 8 | 63.79% | 54.88% | 45.78% | 65.82% | 36.75% | 22.13% |
| release1 9 | 55.17% | 42.60% | 42.73% | 54.57% | 30.87% | 21.60% |
| release1 10 | 82.91% | 19.51% | 52.70% | 18.54% | 34.42% | 20.24% |
| release1 11 | 70.26% | 67.54% | 42.73% | 80.00% | 31.12% | 23.14% |
| release1 12 | 58.70% | 40.85% | 42.74% | 44.96% | 24.95% | 20.74% |
| holdout1 1 | 89.67% | 72.62% | 75.45% | 81.91% | 42.36% | 21.68% |
| holdout1 2 | 81.09% | 38.44% | 62.60% | 46.87% | 35.11% | 21.37% |
| holdout1 3 | 54.17% | 52.02% | 52.71% | 58.18% | 20.63% | 16.57% |
| holdout1 4 | 81.15% | 67.62% | 23.12% | 72.20% | 37.36% | 22.48% |
| holdout1 5 | 76.09% | 36.37% | 50.98% | 48.37% | 25.97% | 25.65% |
| holdout1 6 | 22.61% | 71.61% | 53.21% | 76.24% | 38.61% | 22.17% |
| holdout1 7 | 80.14% | 33.83% | 56.68% | 49.86% | 37.64% | 23.29% |
| holdout1 8 | 66.61% | 53.96% | 48.25% | 64.01% | 33.78% | 22.36% |
| holdout1 9 | 51.44% | 40.20% | 35.45% | 50.73% | 27.77% | 20.14% |
| holdout1 10 | 83.27% | 23.76% | 57.65% | 25.08% | 37.68% | 23.22% |
| holdout1 11 | 69.80% | 66.97% | 40.22% | 79.11% | 31.37% | 22.00% |
| holdout1 12 | 55.87% | 38.65% | 43.37% | 47.53% | 16.83% | 18.88% |
