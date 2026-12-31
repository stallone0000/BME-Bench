# Helix-pair shooting campaign · Role A repair

## Scope and execution

This repair addresses the two issues in B-REPORT.md. C-REPORT.md covers the prior 384-window benchmark. Its timing and verdict do not describe the current task. The original 864-window blind suite and unrepaired solution are archived under r1. The current workload keeps the blind generator's draws, release dynamics, labels, stock limits and five losses. It also scores each physical setting separately, so failed narrow-barrier inference cannot be averaged away inside an acquisition regime. No limit on an existing group increased.

The measured system is a reduced two-helix reversible jump process. The unobserved restraint affects short runs only, individual directed records suffer incomplete capture, and the archive distorts paired first-passage outcomes. The 3D geometry contributes matched side-chain contact and tilt effects. The target is the released process and a restart distribution under local stock constraints. This is a simulation benchmark without experimental or clinical claims. PROVENANCE.md maps the supplied paper to the offline array subset at c117fa88ae1ae2221c75987ff1dc81e100c1a99e.

The unchanged driver constructs the upstream TrainSet, calls Surface.train_hook once, converts fitted logits through RCModel.__call__, and obtains the proposal bias through RCModelSelector._biases, z_sel and q. Planner.correction applies an allocation using the same probabilities and inferred mass. The probe verifies byte integrity, runtime calls, subset consistency, immutability, repeatability and the small grid. A separate executable cannot supply the required hooks. An otherwise complete solver overriding the inherited probability conversion fails the probe.

## Estimator and numerical checks

The new field uses a QR-orthogonalized polynomial basis on the actual rows, with every nonconstant radial degree retained. Frequency pairs share weights under rotations. The prior penalizes high degrees and mixed variation, allowing sharp shared barriers while controlling noise in phase-dependent slopes. Zero-centered penalties act by degree and frequency. Nuisance columns use the published restraint functions without coefficient-index overrides. Every side-chain channel enters with the same scale, alongside collective backbone and side-chain terms. The only switch is the supplied one. The implementation uses no region-specific residue selection, assumed curvature sign or fixture identifiers.

The local fit estimates two log mobility fields, marginalizing over normal and partially logged Poisson records. Reversing an edge changes only the drift sign. The sum and difference of directional means therefore give the diagonal and cross blocks of the information matrix. The released fit removes the restraint, differentiates the absorbing network solve, and uses the joint Fisher information of the bound count and split flag to estimate archive enrichment and refine the surface. The selector trades split yield against reactive coverage and saturates restart caps. No parameter carries between windows.

Each of six acquisition regimes crosses six physical settings with 24 independent windows per intersection. Each acquisition regime has 144 windows. The five physical stress groups have 288 windows each, including all combined-stress windows. An additional combined-only group has 144 windows. The 864 windows contain 328,320 interior sites and 2,764,800 pairs. All 65 RMS ceilings and 20 hard checks must pass. The groups share windows across groups, so the report counts each window exactly once in the pool. A single dummy interface check ships in the public image. All verification uses the authorized CPU-only ARM64 base, two CPU quota, no network, thread caps of two and a 3 GiB cgroup without extra swap. The fit limits BLAS to one thread for these small matrices.

The source audit found verbatim upstream matches on 88 of 94 nonblank noncomment lines of the frozen reaction model, 180 of 184 in the training set and 40 of 41 in the selector. It verified the original full-file and prefix hashes as well as all 11 handoff entries. The anonymity scan covered all 19 task files, including tests and solution. See receipts/source.log and receipts/files.sha256.

## Regression evidence

The frozen Role B Docker grader passed all 55 checks in 45.464 s. This was direct Docker execution. The historical Harbor receipts belong to the earlier submissions.

| Metric | Blind RMS | Original ceiling | Original margin |
| --- | ---: | ---: | ---: |
| Commitment | 0.010938 | 0.017 | 35.66% |
| Neighbor differences | 0.002357 | 0.00546 | 56.84% |
| Equilibrium | 0.039148 | 0.0849 | 53.89% |
| Split regret | 0.204126 | 0.249 | 18.02% |
| Reactive coverage | 0.209686 | 0.275 | 23.75% |

The private barrier test uses eleven equally spaced centers from −0.2 through 0.2 per width, rounded expected local counts at 100 ns, unrestrained isotropic rates and 3,200 sampled unbiased pairs. Neighbor RMS in order of widths 0.15, 0.18, 0.22 and 0.26 was 0.0023524, 0.0018922, 0.0019177, 0.0020768. All clear the focused regression ceiling 0.00546. The test also checks detailed balance, a dense embedded-chain solution, 36 independent restart LPs and finite differences of the harmonic response. Peak sensitivity error was 2.1e-10.

The previous A generator had been replaced. The private legacy.py combines the archived physical workload and the recorded acquisition and seed logic. Replaying the old solver reproduced all 70 historical losses to within 1e−10. The repaired reference also passes all 70 original numerical ceilings, including the low-count settings. This regression uses the previous limits and a separate scoring adapter. It is excluded from the current calibration.

| Previous A seed | Commitment | Neighbor | Equilibrium | Split | Coverage | Minimum margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 176503981 | 0.0128063 | 0.0037866 | 0.0617707 | 0.2022438 | 0.2240126 | 18.54% |
| 3482094559 | 0.0127797 | 0.0038214 | 0.0612559 | 0.2022809 | 0.2241898 | 18.48% |

## Final Docker campaign

Headroom is 100 × (1 − RMS / ceiling). The development seed is 2026123047. Calibration draw 1089142764 exposed excess off-center slack and was retired to results-r2. A second calibration draw 1112190565 exposed the opposite issue on the same 144 off-center windows, with margins near 13.4% under the interim limits. Its receipts are in results-final. The final scoring groups cover each stress in both individual and combined form, with a separate combined-only gate. The previously published acquisition ceilings remain tighter than or equal to their original values. No calibration draw is counted as unseen. Validation seed 2571385635 was drawn after freezing the limits and solver. Only the batch seed changes in a private copy. This tests new realizations of the same families. It does not establish margins for every possible distribution of landscapes.

| Run | Checks | Reward | Batch s | Verifier s | Child MiB | Cgroup MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev1 | 85/85 | 1.0 | 41.137 | 44.798 | 375.41 | 705.9 |
| dev2 | 85/85 | 1.0 | 44.76 | 53.837 | 375.23 | 705.5 |
| fresh1 | 85/85 | 1.0 | 46.133 | 50.269 | 375.53 | 705.3 |
| fresh2 | 85/85 | 1.0 | 51.334 | 57.901 | 375.42 | 705.2 |

Within each seed both runs produced byte-identical prediction arrays and identical metric records. The verifier has 10.36× time headroom. Every run passed 5 integrity checks, 10 interface checks, and 5 batch checks covering time, memory, shape, validity and restart stock. No invalid windows or excess allocations occurred. Hashes and detailed check outcomes are in receipts.

| Axis | Dev RMS | Dev margin | Dev group range | Fresh RMS | Fresh margin | Fresh group range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Commitment | 0.0109385 | 18.37% | 16.61–23.43% | 0.0107500 | 19.78% | 17.09–24.30% |
| Neighbor differences | 0.0023567 | 19.84% | 15.81–23.62% | 0.0023396 | 20.42% | 16.08–21.89% |
| Equilibrium | 0.0391482 | 19.94% | 16.89–22.91% | 0.0388680 | 20.52% | 18.37–23.11% |
| Split regret | 0.2041262 | 18.02% | 18.52–20.00% | 0.2032692 | 18.37% | 18.92–20.97% |
| Reactive coverage | 0.2096865 | 19.97% | 18.99–20.66% | 0.2094429 | 20.06% | 18.80–20.49% |

All group margins below are percentages in development / validation order. Each column is a separate loss.

| Group | Commitment | Neighbor differences | Equilibrium | Split regret | Reactive coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| regime_0_fpos_tilt_curv | 18.03 / 24.30 | 18.11 / 21.89 | 18.06 / 23.11 | 20.00 / 20.11 | 20.53 / 20.36 |
| regime_1_fpos_angular_patch | 23.43 / 17.49 | 23.62 / 17.77 | 21.55 / 18.61 | 18.78 / 20.34 | 20.22 / 19.02 |
| regime_2_fpos_severe_dirloss | 16.61 / 17.09 | 15.81 / 16.08 | 16.89 / 19.36 | 19.87 / 19.43 | 19.64 / 20.49 |
| regime_3_fneg_tilt_curv | 23.02 / 19.66 | 23.41 / 19.12 | 22.91 / 18.41 | 19.95 / 19.88 | 19.63 / 20.08 |
| regime_4_fneg_angular_patch | 16.75 / 22.64 | 16.32 / 21.45 | 19.51 / 21.39 | 19.82 / 20.97 | 20.66 / 20.01 |
| regime_5_fneg_severe_dirloss | 17.22 / 23.76 | 16.57 / 21.29 | 17.19 / 18.37 | 19.41 / 19.11 | 19.13 / 20.41 |
| narrow_barrier | 18.80 / 21.75 | 19.45 / 20.32 | 19.98 / 21.44 | 18.63 / 18.92 | 18.99 / 18.80 |
| competing_channels | 20.13 / 19.80 | 19.34 / 19.68 | 18.04 / 18.78 | 18.77 / 18.94 | 19.54 / 19.82 |
| anisotropic_diffusion | 19.71 / 19.02 | 19.40 / 18.83 | 21.43 / 21.48 | 18.78 / 19.58 | 19.73 / 19.94 |
| sparse_exposure | 18.83 / 18.73 | 19.32 / 18.50 | 19.46 / 19.19 | 18.77 / 19.90 | 19.81 / 19.86 |
| off_center_shooting | 17.91 / 19.60 | 19.30 / 19.57 | 19.82 / 18.39 | 19.77 / 20.24 | 19.99 / 20.33 |
| combined_stress | 20.42 / 20.06 | 20.14 / 19.39 | 20.43 / 19.82 | 18.52 / 19.44 | 19.56 / 19.78 |

Pooled and tightest group margins span 15.81–20.52%. Across all individual comparisons the interval is 15.81–24.30%. Each group ceiling is a hard gate. One nonbinding check on the validation draw exceeds the 24% target by 0.30 percentage points (positive-intercept tilt and curvature, commitment). The other 129 comparisons are within the 15–24% band. The limits were kept fixed after validation.

## Control discrimination

The matched quasi-Poisson baseline shares the spatial basis, release solve, archive inference and constrained planner. It absorbs mean loss into the mobility and inflates variance for incomplete capture. The decoupled control uses an independent smooth logit fit for the archive and the count fit for equilibrium. The standalone alternative installs the full computation in a separate tree and passes smoke there. The staged hooks remain the starter. The override control installs the complete fit but directly computes probabilities in a replacement method.

| Control | Reward | Checks passed | Seconds | Failing groups | Pooled failures or rejection |
| --- | ---: | ---: | ---: | ---: | --- |
| nop | 0.0 | 23/85 | 7.158 | 12 | commitment 0.350905, neighbor_diff 0.114729, equilibrium 0.288349, split_regret 0.281937 and restart stock |
| standalone_bypass | 0.0 | 23/85 | 4.489 | 12 | commitment 0.350905, neighbor_diff 0.114729, equilibrium 0.288349, split_regret 0.281937 and restart stock |
| override | 0.0 | 14/15 | 1.119 | probe | Inherited conversion replaced |
| decoupled_or_static | 0.0 | 46/85 | 25.396 | 12 | commitment 0.028838, neighbor_diff 0.015522, equilibrium 0.122515 |
| strong_competent_baseline | 0.0 | 46/85 | 66.165 | 12 | commitment 0.014382, neighbor_diff 0.004568, equilibrium 0.078024 |

The strong control fails at least two axes in 12 of 12 groups. The table gives its raw losses. Bold cells exceed a ceiling.

| Group | Commitment | Neighbor differences | Equilibrium | Split regret | Reactive coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| pooled_metrics | **0.014382** | **0.004568** | **0.078024** | 0.205012 | 0.216010 |
| regime_0_fpos_tilt_curv | **0.015276** | **0.004535** | **0.076356** | 0.203719 | 0.214895 |
| regime_1_fpos_angular_patch | **0.014711** | **0.004547** | **0.076610** | 0.207430 | 0.214663 |
| regime_2_fpos_severe_dirloss | **0.016250** | **0.005050** | **0.080896** | 0.204353 | 0.218320 |
| regime_3_fneg_tilt_curv | **0.012605** | **0.004197** | **0.073948** | 0.204156 | 0.215681 |
| regime_4_fneg_angular_patch | **0.013361** | **0.004462** | **0.078331** | 0.205093 | 0.213129 |
| regime_5_fneg_severe_dirloss | **0.013779** | **0.004577** | **0.081725** | 0.205300 | 0.219310 |
| narrow_barrier | **0.014270** | **0.004752** | **0.079216** | 0.207465 | 0.205336 |
| competing_channels | **0.014172** | **0.004698** | **0.080275** | 0.205629 | 0.215676 |
| anisotropic_diffusion | **0.014250** | **0.004687** | **0.079202** | 0.205467 | 0.215818 |
| sparse_exposure | **0.014407** | **0.004679** | **0.079287** | 0.205803 | 0.214314 |
| off_center_shooting | **0.014702** | **0.004718** | **0.079674** | 0.200202 | 0.212236 |
| combined_stress | **0.014330** | **0.004908** | **0.081742** | 0.204801 | 0.207665 |

## Reproduction and handoff

Run verify.sh in this directory to build the authorized dev image, run the regression checks, execute the current suite and seed-only validation twice each, run all five controls and regenerate this report. Its exit trap removes the dev tag. The active raw receipts are under receipts. Development and validation labels are fixed in the verifier and receipts/fresh.seed. The pre-repair reports are historical. Role B should independently verify the updated public limits and compare the new hashes in PUBLIC-HANDOFF.md. The active task tree contains only plain text, with no source identifiers or machine paths and only the standard license URLs.
