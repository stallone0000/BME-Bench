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
