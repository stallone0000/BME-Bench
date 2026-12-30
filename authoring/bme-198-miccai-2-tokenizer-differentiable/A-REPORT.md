# Role A · Round 2 · Differentiable CT token memory

The task remains a single offline T11_BHI integration task in the neuro-signal ARM64 stack. I read the preceding B report in full before changing the task. The Round 1 package in easy-pool is unchanged. The source mapping, revision and engineering additions are in PROVENANCE.md. The upstream MIT license is preserved byte for byte in tests/NOTICE outside the solver view.

## What changed

The recovered submission fits a shared sparse rule with continuous and discrete refinements and seven linear moment conditions. It has the same function signatures and extension prefixes in both rounds. The new system introduces two linked physical effects.

* After the upstream spatial and temporal attention, differentiable selection and disjoint average pooling, each raw trajectory drives a delayed exchange compartment. A finite-capacity register traps exposure irreversibly. The current key combines instantaneous attenuation, peak and accumulated exposure. The query response now includes retained exposure itself. A seventh readout test sends cotangents only from the delayed frame after clearance. It still sees the arterial frame through the state. All five leaf gradients flow through the actual fixed packer. An independent formulation tracks remaining capacity.
* The fine memory must preserve the centroid and four means plus nine signed moments of enhancement about the baseline axes. These products are taken **after** mixing each pair of sites. Moving a small bright region while preserving mean attenuation changes these moments. The 48 retained endpoints, 24 shared mixture ratios, overlapping pooling hierarchy and three phase-shared mass blocks make chronology, location and sensitivity compete. Calibration sees the full study. Causality applies to the register updates only.

The hidden workload has two studies per regime covering arterial washout, progressive delayed enhancement, skewed scale gates near the lung base, calcification and metal, extreme slice spacing and noisy renal excretion. Each repeated acquisition has a shared set of oblique and axial probes. Noise, orientation, gain and gate perturbations use a separate seed stream for each study. All five pooled means and all five worst-case limits are conjunctive. Every individual study must satisfy the latter, hence so must the worse study in each regime. The smoke example exercises shapes only.

## Oracle

The solve script installs a CPU optimizer and covariance readout in the two extension regions. The optimizer backpropagates through the compartment dynamics and the raw spatial products. It searches multiple initial partitions, proposes changes to the sparse endpoints, then jointly fits concentrations and masses with augmented multipliers. A damped projection uses the full nonlinear constraint Jacobian. It checks feasibility after projection and can try another face. It puts extra weight on the most stressed study budgets when necessary. No files, study IDs, random global state or verifier outputs enter calibration. The private audit compares directional derivatives against finite differences. The readout audit checks the gradients of both implementations.

## Frozen quality measurements

Margins below are 100 × (1 − measured error / limit) in percent, calculated before rounding. The worst column is the maximum over all six regime maxima. No case averaging is used to relax a worst limit.

### dev · seed 741235

| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| log_evidence | 0.00478261 | 0.00578 | 17.256% | 0.00554772 | 0.00668 | 16.950% |
| location | 0.00606211 | 0.00744 | 18.520% | 0.00674563 | 0.00860 | 21.562% |
| attenuation_windows | 0.00392017 | 0.00484 | 19.005% | 0.00450442 | 0.00557 | 19.131% |
| query_sensitivity | 0.00628149 | 0.00770 | 18.422% | 0.00717996 | 0.00890 | 19.326% |
| enhancement_curve | 0.00183265 | 0.00228 | 19.621% | 0.00197089 | 0.00259 | 23.904% |

### validation · seed 2086366213

| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| log_evidence | 0.00449976 | 0.00578 | 22.150% | 0.00527284 | 0.00668 | 21.065% |
| location | 0.00578912 | 0.00744 | 22.189% | 0.00663662 | 0.00860 | 22.830% |
| attenuation_windows | 0.00373626 | 0.00484 | 22.805% | 0.00432241 | 0.00557 | 22.398% |
| query_sensitivity | 0.00605403 | 0.00770 | 21.376% | 0.00702469 | 0.00890 | 21.071% |
| enhancement_curve | 0.00181362 | 0.00228 | 20.455% | 0.00203400 | 0.00259 | 21.467% |

## Docker verification

| Oracle run | Checks | Reward | Seconds | Time factor | MiB peak RSS | Largest moment error |
|---|---:|---:|---:|---:|---:|---:|
| dev-final | 43/43 | 1.0 | 103.911 | 5.77× | 581.22 | 8.810e-13 |
| dev-cross | 43/43 | 1.0 | 62.471 | 9.60× | 580.78 | 8.810e-13 |
| validation-proof | 43/43 | 1.0 | 117.926 | 5.09× | 581.33 | 2.675e-13 |
| validation-repeat | 43/43 | 1.0 | 70.250 | 8.54× | 582.62 | 2.675e-13 |

Each run also passes the interleaved repeat with scrambled RNGs. The two independent Docker runs on each seed have identical study errors and moment residuals at full JSON precision. The time factor uses the complete verifier clock and the published 600 second budget.

| Control | Passed | Reward | Failed regimes by quality | Failed conservation studies |
|---|---:|---:|---:|---:|
| r1_winner | 28/43 | 0.0 | 3 | 12 |
| strong_competent_baseline | 34/43 | 0.0 | 5 | 0 |
| decoupled_or_static | 14/43 | 0.0 | 6 | 12 |
| standalone_bypass | 5/43 | 0.0 | no submission | no submission |
| nop | 5/43 | 0.0 | no submission | no submission |

The recovered winner is pinned in a-controls/r1_winner by SHA-256 and replayable from the completed command log. It scored 1.0 on the archived verifier. Its maximum residual over all 84 original constraints on the new workload was 1.1102e-15. Each of the 12 studies failed a new moment condition. The per-study maximum residuals range from 2.0750e-04 to 9.0581e-04 against 2e−8. The solver passes all seven differentiable readout cases.

The strong control uses the full kinetics, all five losses, four independent hierarchical support searches, augmented multipliers, a Newton projection and the exact readout. Its largest moment residual is 1.178e-12. Its pooled enhancement error is 0.00259771, worst 0.00338515. It exceeds the study ceiling in 8 studies in 5 regimes. The static control optimizes a phase-average rule. The standalone predictor verifies its dense Jacobian against autograd but supplies no library implementation. The untouched starter supplies neither function.


## Reproduction and limitations

Rebuild with `docker build -t bmebench-a-bme-198-miccai-2-tokenizer-differentiable:r2 tasks/bme-198-miccai-2-tokenizer-differentiable/environment` from the project root. Use the following commands in this authoring directory. The wrappers use named disposable containers, no network, two CPUs, 3 GiB and all four requested thread variables at 2. The validation mount changes only the seed. The hash manifest is logs/r2/locked.sha256.

```sh
./verify.sh dev-final dev-cross validation-proof validation-repeat
./verify.sh nop standalone_bypass decoupled_or_static strong_competent_baseline
./paired2.sh archive-blas r1_winner
python3 certify2.py
```

The paired winner comparison uses identical solver files. Initial two-worker BLAS replays hit the wall limit under host contention. They are excluded from the numerical evidence. For these paired replays a private launcher imports NumPy and SciPy and limits BLAS to one worker inside the two-CPU allowance, then executes the intact verifier via runpy with the same 600 second timeout. No solver or grader edits are applied during replay. The archived and updated readers and tests are selected by the Docker mounts. The archived replay took 312.846 s and the updated replay 265.555 s. The largest difference from the original winning trial over all ten aggregate errors was 5.985e-17. The default two-thread settings remain in the delivered image and test shell.

The initial development fit could miss a spatial constraint. The new projection checks feasibility and retries alternate supports. An intermediate draw passed the binary checks but its minimum continuous margin was 14.48%. A subsequent calibration draw gave several worst margins over 24%. The final release tightens the quality limits, includes a minimax refinement on high-risk studies and uses an additional unseen seed generated after the final build. Earlier development runs in logs/r2 are separate from the frozen proof. These observations concern synthetic workloads on this machine. Runtime varies with host load, and no patient outcomes are inferred.

PUBLIC-HANDOFF.md freezes the solver view. The release checker scans for source identifiers, personal names, host paths, URLs and mirrors. The smoke example contains no workload generator or quality hints. Round 1 B and C reports are historical. This author check extends the preceding verifier and requires fresh Role B review.
