# Role A round-zero verification

## Scope and fit

The shipped task is an inverse problem on 1 mm brain MRI volumes. It uses all 15 nonempty contrast subsets in the upstream channel order. The T1c-only regime has 80 exams, the other single-sequence regimes have 24 each and multiple-sequence regimes have 10 each. Each suite has 262 independent crops and 5,751,424 voxels. The score weights all regimes equally. No clinical claims or patient data are involved.

Stage 0 passed for a reduced inference graph. The original 72-hour training experiment and 18 GB GPU training prerequisite are outside this benchmark. The authorized ARM64 imaging base runs the extracted core directly in PyTorch on CPU. CPU use is intentional despite the seed's suggested GPU. No GPU reservation or compose file is needed. No package, model or dataset downloads were performed. The task keeps the normal Harbor main-container verifier.

Each crop includes a subject-specific normal parenchyma reference with folded tissue interfaces, a case-specific response panel, and noisy magnitude scans. There are spatially varying biological responses, lobulated edema, eccentric core, patchy enhancement, a cavity, partial volume, smooth log-gain variation, phase ghosts and heteroscedastic quadrature noise. Unobserved compartment boundaries and receive fields must be estimated from a single exam. Fitting pure voxel labels can sharpen visible contrast while misclassifying boundary mixtures. Excessive smoothing erases enhancement. Copying noisy values into the synthesis branch damages gradients. The challenge couples these errors through the shared response model and paired gate.

## Source integration

See PROVENANCE.md for exact origin. The active forwards in fusion.py and branches.py and retrieval in memory.py were extracted by Python AST, anonymized and renamed. Dead convolution parameters unused by the upstream forward were dropped. The fixed engine embeds compatibility in a diagonal Gaussian latent with one prior and explicit available-sequence selection, then uses its mean and uncertainty. Bidirectional half-scale axis lines use the stabilized matrix-memory kernel with evidence-dependent queries and keys. This bounds quadratic storage. Both decoder branches pass through the original channel and spatial excitation with deterministic weights, followed by coupled label and partial-volume projections. This is an inference adaptation with calibrated signal features and new boundary conditions, without pretrained parameters or a claim of reproducing paper scores.

The two edit points are inside these upstream classes. The verifier hashes the frozen operators, checks both extension syntax trees against the starter, and checks the surrounding syntax. It invokes the graph itself. A separate process computes hidden truth and scores fixed-size outputs, so no reference labels or metrics are passed to the candidate. These integration checks assume cooperative execution inside the shared root container.

## Reference

The reference estimates multiplicative drift using robust regression on peripheral log ratios, compensates magnitude bias and estimates local uncertainty. A connected envelope and tissue evidence drive shape-adaptive spatial priors using both the local and memory features. A compiled coordinate sweep optimizes categorical mean field with a neighborhood penalty, accounting for partial volume through backprojected residuals and a truncated autocorrelation stencil. Updates include the self-interaction correction for discrete labels. A separate constrained unmixing step refines image fractions before the paired gate. All steps are deterministic, including tie handling in the final engine. No learned convergence target or elapsed-time score is used.

## Calibration history

A first classical control had weak sensitivity to lesion displacement and tissue overlap. The final strong control includes robust bias fitting outside the central crop, noise-weighted tissue costs, a subject-specific mass center, anatomical priors, multiscale evidence, Potts mean-field iterations and ten projected simplex steps for partial volume. At six exams per regime this stronger control beat the early relaxation-based reference on completion. This prompted the spatially coupled compiled solver above. A pilot on seed 300019 was used to assess variability before fixing sample counts. The first stress seed 37518062 exposed a native T1 core loss of 0.16936 against the original 0.156 ceiling. It became a regression case. Diagnostics showed small field residuals alone could not explain the miss. The revised reference uses a harmonic log-field fit with local confidence-weighted correction and recenters the inner compartments from saturated deviations from the edema response. This reduced that core loss to 0.09678. Final ceilings use the revised reference. Independent stress seed 81264731 passed both runs but WT margins were only 14.56% pooled and 12.92% worst. WT limits moved from 0.0328 and 0.0845 to 0.0336 and 0.087. No solver, stimuli, other limits or metric definitions changed in this last calibration. Both suites and negative controls ran again. Seed 56422790 was then evaluated as an extra blind holdout. It passed but exposed T1c-only WT variability. Across the four seeds the 24-exam means ranged from 0.0693 to 0.0830. Extending this regime to 80 exams without removing any cases narrowed the range to 0.0725–0.0737. The public contract and verifier were updated together. A further sensitivity check explored extra FLAIR cases. The shipped FLAIR regime remains at 24.

The final evaluation uses the same frozen solver and independent anatomy draws throughout. In this final calibration, WT and TC regime ceilings changed from 0.087 and 0.123 to 0.089 and 0.1265, TC pooled from 0.082 to 0.0835, ET regime from 0.253 to 0.251 and completion regime from 0.047 to 0.0469. Independent refers to the scans and the locked estimator. Both stress and additional holdout results informed scoring calibration. No inference parameters were fitted to either. The stronger control and every other control were rerun. The benchmark has yet to receive a separate blind role-B evaluation.

## Operator intervention

Using the installed solution with the first development crop from each of the 15 regimes, a private diagnostic compared the full graph to three separate interventions. Over 60 evaluations it observed 60 Gaussian forwards, 180 matrix-memory calls and 60 paired gate calls. The interventions ran after the respective operator and changed all 15 reconstructed studies in every row.

| Intervention | Changed voxel labels | Image RMS change |
|---|---:|---:|
| Zero posterior mean | 573 | 0.001102 |
| Uniform memory retrieval | 354 | 0.000777 |
| Identity paired gate | 570 | 0.004351 |

See a-controls/probe.py and results/probe.log. This diagnostic measures operator dependence.

An independent private metric check used fresh seed 50246, exact predictions, perturbed nonzero-label boundary voxels, shifted masks and channel-specific image residuals. Direct voxel and positive-edge enumeration matched all five vectorized losses to 1e-12 absolute tolerance for all 15 masks. See results/audit_score.log and a-controls/audit_score.py.

After the final freeze, seed 4729061 was reserved for a separate blind test with no subsequent adjustment. All task file digests including the private grader and solver were recorded before this test in final-freeze.sha256.

## Negative controls

All four controls ran on clean installs in separate offline containers. The first two fail before scoring because both extensions must be changed. The detached implementation writes a standalone nearest-tissue predictor. The static control corrects one gain per contrast and sends the same pointwise evidence to both branches.

| Control | Reward | WT | TC | ET | Completion | Gradient | Regimes over any cap | Regimes over ≥2 caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | integration | — |
| standalone_bypass | 0.0 | — | — | — | — | — | integration | — |
| decoupled_or_static | 0.0 | 0.2701314 | 0.5568889 | 0.5057379 | 0.1077847 | 0.0795330 | 15 | 15 |
| strong_competent_baseline | 0.0 | 0.0526296 | 0.1553972 | 0.2210083 | 0.0390673 | 0.0334073 | 15 | 9 |

Strong control regime means and exceeded caps in verifier order.

| Mask in T1c,T1,FLAIR,T2 order | WT | TC | ET | Completion | Gradient | Over |
|---|---:|---:|---:|---:|---:|---|
| 1000 | 0.1194935 | 0.1696879 | 0.1829234 | 0.0528891 | 0.0336578 | WT, TC, completion, gradient |
| 0100 | 0.0739186 | 0.2049101 | 0.2756806 | 0.0632731 | 0.0389060 | TC, ET, completion, gradient |
| 0010 | 0.0296158 | 0.1265824 | 0.3327581 | 0.0511047 | 0.0368090 | TC, ET, completion, gradient |
| 0001 | 0.0413376 | 0.1496020 | 0.1818223 | 0.0400679 | 0.0323279 | TC, gradient |
| 1100 | 0.0890386 | 0.1781265 | 0.2322944 | 0.0481074 | 0.0355721 | WT, TC, completion, gradient |
| 1010 | 0.0609454 | 0.1845503 | 0.2651378 | 0.0178871 | 0.0334319 | TC, ET, gradient |
| 1001 | 0.0557923 | 0.1132252 | 0.1383241 | 0.0316763 | 0.0367692 | gradient |
| 0110 | 0.0438778 | 0.1264522 | 0.2057952 | 0.0446721 | 0.0331277 | gradient |
| 0101 | 0.0261201 | 0.1488845 | 0.2150125 | 0.0421238 | 0.0283532 | TC |
| 0011 | 0.0509305 | 0.1671806 | 0.2776964 | 0.0392350 | 0.0372794 | TC, ET, gradient |
| 1110 | 0.0238985 | 0.0925022 | 0.1300868 | 0.0216080 | 0.0307109 | gradient |
| 1101 | 0.0662211 | 0.2632783 | 0.3092924 | 0.0469928 | 0.0326584 | TC, ET, completion, gradient |
| 1011 | 0.0368232 | 0.0794934 | 0.0871328 | 0.0139332 | 0.0305197 | gradient |
| 0111 | 0.0267449 | 0.1210166 | 0.1898018 | 0.0452609 | 0.0289283 | gradient |
| 1111 | 0.0446865 | 0.2054653 | 0.2913664 | 0.0271781 | 0.0320573 | TC, ET, gradient |

The strong control had 0 complete misses and maximum normal false-positive fraction 0.0179481. Its pooled failures were WT, TC, ET, completion, gradient. The status count uses the stricter multi-axis failure definition.

## Reference replay

Development, stress, additional holdout and final blind suites each ran twice consecutively in fresh containers. The earlier failure seed also ran once as a separate regression test. All 75 printed regime means and both sets of summary errors matched across repeats within each suite. Development seed 911763 used tests/test.sh. Stress seed 81264731, additional holdout 56422790 and final blind seed 4729061 used the same grade.py with a seed override. Scores and limits are dimensionless except gradient intensity per mm. Headroom is 100 × (limit − loss) / limit, using the worst of 15 regime means for maximum rows.

| Axis | Limit | Dev | Margin | Stress | Margin | Holdout | Margin | Blind | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pool WT | 0.0336 | 0.02683684 | 20.13% | 0.02798169 | 16.72% | 0.02715219 | 19.19% | 0.02703566 | 19.54% |
| pool TC | 0.0835 | 0.06565118 | 21.38% | 0.06821777 | 18.30% | 0.07035530 | 15.74% | 0.06965357 | 16.58% |
| pool ET | 0.122 | 0.09530107 | 21.88% | 0.09772030 | 19.90% | 0.09978623 | 18.21% | 0.09979308 | 18.20% |
| pool completion | 0.031 | 0.02463706 | 20.53% | 0.02574640 | 16.95% | 0.02567655 | 17.17% | 0.02574859 | 16.94% |
| pool gradient | 0.0235 | 0.01883055 | 19.87% | 0.01902667 | 19.04% | 0.01906208 | 18.88% | 0.01907168 | 18.84% |
| worst WT | 0.089 | 0.07269382 | 18.32% | 0.07293309 | 18.05% | 0.07367699 | 17.22% | 0.07143656 | 19.73% |
| worst TC | 0.1265 | 0.09744684 | 22.97% | 0.10229994 | 19.13% | 0.10658226 | 15.75% | 0.11438538 | 9.58% |
| worst ET | 0.251 | 0.19640035 | 21.75% | 0.20971626 | 16.45% | 0.18615149 | 25.84% | 0.18848556 | 24.91% |
| worst completion | 0.0469 | 0.03710228 | 20.89% | 0.03918477 | 16.45% | 0.03571948 | 23.84% | 0.03768130 | 19.66% |
| worst gradient | 0.0288 | 0.02331563 | 19.04% | 0.02389470 | 17.03% | 0.02295286 | 20.30% | 0.02267905 | 21.25% |

Across all suites, all five pooled axes have 15.74% to 21.88% headroom. Development and stress meet the 15%–24% target on all five regime maxima. The additional holdout has 25.84% headroom for the ET maximum. The final blind run has 9.58% headroom on the TC maximum (T2 alone) and 24.91% on the ET maximum. These secondary ceilings all passed. The blind test is reported without recalibration.

Regression 37518062 passed the revised limits. In table order, pooled losses were 0.0267874, 0.0678005, 0.1026614, 0.0257643, 0.0191100 and maxima were 0.0725519, 0.0967791, 0.2127797, 0.0382251, 0.0234039.

| Run | Reward | No overlap (must be 0) | Max normal FP (≤2%) | Seconds | 600 s factor | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 0 | 0.849% | 80.19 | 7.48× | 467.24 |
| dev2 | 1.0 | 0 | 0.849% | 84.74 | 7.08× | 463.21 |
| fresh1 | 1.0 | 0 | 1.061% | 103.98 | 5.77× | 464.57 |
| fresh2 | 1.0 | 0 | 1.061% | 105.77 | 5.67× | 465.08 |
| holdout1 | 1.0 | 0 | 1.251% | 78.42 | 7.65× | 461.52 |
| holdout2 | 1.0 | 0 | 1.251% | 81.27 | 7.38× | 465.85 |
| blind1 | 1.0 | 0 | 0.839% | 78.26 | 7.67× | 464.77 |
| blind2 | 1.0 | 0 | 0.839% | 84.47 | 7.10× | 464.88 |
| regression | 1.0 | 0 | 0.932% | 88.12 | 6.81× | 466.65 |

Successful runs also passed all mandatory file, method, shape, finite value, evidence normalization, image range and label checks. The single categorical output enforces nesting. These are binary conditions. Normal false positives are a per-exam safety guard, separate from the five optimized axes. The Docker memory cap is 3 GiB without swap. Cgroup peaks include the worker and verifier. CPU execution used zero VRAM. Timing covers the evaluation loop including worker startup, excluding image creation and installation. Raw logs are under results/.

## Reproduction and limits

Run build.sh, check.sh, blind.sh, run.sh score, run.sh regression 37518062, run.sh regression 56422790 and run.sh probe from this authoring directory. Private run.sh uses the mandated image tag, two CPUs, four thread limits, automatic removal, no networking and the same read-only tests and solution mounts each time. Public hashes are in PUBLIC-HANDOFF.md. These checks establish discrimination against the measured controls. No independent role-B or frontier-model trial has been performed here.
