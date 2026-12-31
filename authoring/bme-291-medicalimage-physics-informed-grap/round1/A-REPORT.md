# Round 1 engineering report

## Scope and physical interpretation

The task remains a single subject-specific peak-systolic inverse problem in the carotid graph code. See PROVENANCE.md for the source mapping, exact revision and study scope. The public main.py and transforms/fem.py have identical bytes to Round 0. Their graph path computes the directed neighborhood Jacobian, contracted second differences, continuity, convective and viscous momentum terms and projected wall traction. The verifier independently recomputes all diagnostics. parity.sh extracted the original six functions from the local checkout and evaluated identical edges in PyTorch on one additional phantom per regime. The measured result was 6 cases, max absolute C M T errors [0.00000000e+00 4.36557457e-11 4.44089210e-16].

The controlled extension models phase and magnitude of a mixed stationary and moving voxel. A latent moving fraction changes with position and slab, and each channel of each slab can sample a different beat amplitude. Both encodings wrap. The bulk-flow target belongs to a reference beat. Correcting the background alone cannot restore the missing velocity scale. The instantaneous velocity must obey no slip and all 25 section fluxes even where both acquisitions drop out. The model uses manufactured kinematics and a simplified coherent signal, with no patient material, real sequence reconstruction, pressure solution or clinical cutoffs.

The private generator uses curved, tapered disks, rotation, node permutations and directed 13-neighbor graphs. It transports a blunt base profile and smooth displacement and stream potentials through the tube. Localized axial perturbations add focal redistribution and swirl. The grader checks the clean field against the same safety limits before scoring. Groups emphasize beat disagreement, wall mixing, bulb and jet aliasing, vortex with contiguous loss, drift with phase corruption, and combined low signal. Each includes 144 different vessels. Regime labels, latent parameters, sampling weights and seeds stay private.

## Inference and scoring

The public document defines the forward signal, observables, frame conventions, invariants and scoring. Only an 80-point interface smoke is bundled. The private implementation fits a robust quadratic background and estimates fraction offsets from complex circle residuals. It couples wrap assignments, vector reliability, slab scaling and the field using iterative weighted fits. The small block of beat amplitudes is eliminated in the linearized normal equations. A no-slip potential basis transports section flux, with disk integrals centered using the supplied quadrature. Factoring the design into section and longitudinal matrices reduces the cost of repeated fits. The solver uses only input arrays and installed CPU libraries.

Field accuracy competes with outlier rejection. Secondary motion and wall traction reward resolved transverse and near-wall structure. Smoothing can improve the double-dropout error while erasing localized shear. Continuity and momentum compare the reconstructed derivatives to clean graph derivatives, so zeroing the residuals is insufficient. All six per-case errors must meet both their regime mean ceilings and their pooled mean ceilings. Speed, wall and mass constraints apply to every vessel individually.

## Winner recovery

The replay in a-controls/r0_winner includes the workspace-writing portions of trajectory items 7, 13, 16, 19 and 22. Scratch replay on the archived starter produced identical files to those installed on both tasks. The rebuilt archived environment and archived verifier reproduced 81/81 checks, reward 1.0 and exact equality of all 65 original regime and pooled values. See runs-r1/replay.json, winner.sha256 and original/results.json. The unchanged code completed all 864 new vessels. Its use of the higher encoding as an unwrapped anchor and of gain as linear attenuation is inconsistent with the new acquisition.

## Docker runs

All evidence below comes from direct Docker runs on ARM64 using the physics-robotics base with tag bmebench-a-bme-291-medicalimage-physics-informed-grap:r1. run.sh launches disposable isolated containers with two CPUs, no network, 3 GiB memory plus swap combined and all four launch thread counts set to two. The verifier runs one unprivileged, single-threaded numerical worker with the GPU hidden. Durations cover test.sh from integrity checking through reward output. Runtime margin uses the stricter 580 s budget. Memory is the cgroup peak including installation. Files live under runs-r1/<run>. No native Harbor solver trial was run for Round 1.

| Run | Checks passed | Reward | Seconds | Peak MiB | Runtime margin |
|---|---:|---:|---:|---:|---:|
| dev1 | 58/58 | 1.0 | 47.392 | 53.2 | 12.24× |
| dev2 | 58/58 | 1.0 | 55.452 | 52.9 | 10.46× |
| fresh1 | 58/58 | 1.0 | 67.075 | 53.4 | 8.65× |
| fresh2 | 58/58 | 1.0 | 67.651 | 52.9 | 8.57× |
| r0_winner | 16/58 | 0.0 | 270.118 | 85.5 | 2.15× |
| strong_competent_baseline | 16/58 | 0.0 | 77.230 | 53.5 | 7.51× |
| decoupled_or_static | 16/58 | 0.0 | 39.691 | 52.8 | 14.61× |
| standalone_bypass | 56/58 | 0.0 | 68.776 | 53.4 | 8.43× |
| nop | 13/28 | 0.0 | 0.587 | 43.2 | 988.06× |

## Discrimination

The strong baseline uses the same drift removal, complex signal demixing, potential space, flux constraints, wrapped robust regression and noise model as the reference implementation. It performs a 51-point circular profile search per slab and encoding for beat amplitudes before fitting the field. Fixing those estimates loses the feedback between velocity shape and calibration. The static control transports a flux-normalized parabolic profile with the supplied section slopes. The standalone implementation performs the full numerical reconstruction by replacing the public entry point, omitting the required reconstruction hook. Its accuracy is identical to the oracle and the two pipeline checks reject it. The untouched starter raises NotImplementedError on the first case.

| Control | Regimes failed | Quantitative misses | Field | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 6/6 | 42/42 | 0.481303 | 0.164613 | 0.338151 | 0.079933 | 0.113533 | 0.564488 |
| strong_competent_baseline | 6/6 | 42/42 | 0.040936 | 0.015789 | 0.040055 | 0.007321 | 0.010272 | 0.059472 |
| decoupled_or_static | 6/6 | 42/42 | 0.264802 | 0.165756 | 0.291042 | 0.032826 | 0.054508 | 0.316696 |
| standalone_bypass | 0/6 | 0/42 | 0.013717 | 0.009668 | 0.015502 | 0.003792 | 0.005201 | 0.018611 |

- r0_winner physical checks recorded fails=0 max_spd=2.5000 max_wall=0.000e+00 max_flux_err=1.332e-15.
- strong_competent_baseline physical checks recorded fails=0 max_spd=2.4086 max_wall=0.000e+00 max_flux_err=1.998e-15.
- decoupled_or_static physical checks recorded fails=0 max_spd=2.0771 max_wall=0.000e+00 max_flux_err=1.776e-15.

### Regime detail for the strong control

| Group | Field | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.0300077 | 0.0123094 | 0.0301130 | 0.0056368 | 0.0076099 | 0.0417979 |
| R02 | 0.0349735 | 0.0129130 | 0.0377532 | 0.0070665 | 0.0083648 | 0.0487694 |
| R03 | 0.0602531 | 0.0206591 | 0.0546389 | 0.0097477 | 0.0144991 | 0.0938241 |
| R04 | 0.0352022 | 0.0159038 | 0.0340940 | 0.0063671 | 0.0097873 | 0.0510386 |
| R05 | 0.0367939 | 0.0140551 | 0.0366525 | 0.0067287 | 0.0089198 | 0.0532478 |
| R06 | 0.0483872 | 0.0188914 | 0.0470779 | 0.0083782 | 0.0124528 | 0.0681530 |
| Pooled | 0.0409363 | 0.0157886 | 0.0400549 | 0.0073208 | 0.0102723 | 0.0594718 |

## Freeze and validation

An initial 96-vessel-per-regime freeze scored 1.0 on both development and seed 256038204. Four holdout margins were outside the target band, ranging from 14.87% to 27.69%. The initial tree and results are retained under runs-r1/initial. That seed became part of calibration. We increased each group to 144 independent vessels, preserving the first 96, and recalibrated on development and stress measurements. Neither the solver nor the signal model changed. The pre-freeze runs are calibration data only. In particular the pilot used provisional ceilings.

limits.py uses sample-count weighting of the 144-case development and stress groups, the 96-case groups starting at 2267185 and the 64-case groups starting at 882931. It targets 19.5% headroom with a half-point buffer inside the requested band for the two 144-case calibration suites. freeze.sh builds the environment, checks it, saves the file digests, then draws an independent validation seed. Development starts at 7096214. The final validation seed is 901315784. Within each suite the case seed is the base plus 100 times the zero-based regime index plus the case index and an additional 1000 for indices 96 through 143. run.sh overrides only the seed line on validation. An independent data audit found that the stated maximum low-range half-period needed to cover 0.4644 m/s. The final public upper bound is 0.47 m/s. After the seed draw only that documentation bound and the corresponding file hash changed. The pre-erratum hashes and first holdout are preserved in runs-r1/pre-erratum. The solver, phantom generator, seed and ceilings stayed fixed. Both populations passed check_data.sh, covering schema, missingness, velocity ranges, graph structure, frame, areas, clean flux and no slip. See runs-r1/data.log. The full arrays of per-case measurements match exactly between the two executions of each suite. The same public limits apply to both.

The tables give group means and percentage headroom, computed as 100 × (1 − mean / ceiling). This band applies to all 42 statistical error ceilings. Per-vessel hard constraints, diagnostic equality and resource budgets are separate checks.

### dev1

Headroom spans 16.578% to 21.410%. Physical results were fails=0 max_spd=2.0927 max_wall=0.000e+00 max_flux_err=1.998e-15.

| Group | Field | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.0128333 (19.42%) | 0.0090114 (19.06%) | 0.0142060 (19.70%) | 0.0035001 (19.83%) | 0.0047952 (18.12%) | 0.0171369 (21.37%) |
| R02 | 0.0140101 (19.20%) | 0.0095770 (19.11%) | 0.0164414 (18.61%) | 0.0036998 (19.27%) | 0.0048885 (20.07%) | 0.0183306 (20.18%) |
| R03 | 0.0112405 (19.70%) | 0.0082442 (19.53%) | 0.0120821 (20.73%) | 0.0039945 (16.59%) | 0.0047714 (18.96%) | 0.0159906 (20.42%) |
| R04 | 0.0144395 (18.72%) | 0.0105365 (17.77%) | 0.0159967 (19.33%) | 0.0037063 (21.41%) | 0.0057884 (16.96%) | 0.0204985 (16.58%) |
| R05 | 0.0141087 (18.44%) | 0.0095909 (18.61%) | 0.0160734 (18.59%) | 0.0037272 (18.37%) | 0.0050179 (18.34%) | 0.0188326 (18.69%) |
| R06 | 0.0156703 (20.00%) | 0.0110491 (19.70%) | 0.0182121 (20.33%) | 0.0041263 (19.36%) | 0.0059419 (18.95%) | 0.0208774 (20.56%) |
| Pooled | 0.0137171 (19.24%) | 0.0096682 (18.95%) | 0.0155019 (19.52%) | 0.0037923 (19.33%) | 0.0052005 (18.55%) | 0.0186111 (19.59%) |

### fresh1

Headroom spans 15.260% to 23.385%. Physical results were fails=0 max_spd=2.0990 max_wall=0.000e+00 max_flux_err=2.331e-15.

| Group | Field | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.0127805 (19.75%) | 0.0090185 (18.99%) | 0.0143295 (19.00%) | 0.0036682 (15.98%) | 0.0048613 (16.99%) | 0.0176213 (19.15%) |
| R02 | 0.0139360 (19.63%) | 0.0095360 (19.46%) | 0.0163029 (19.29%) | 0.0035688 (22.13%) | 0.0049058 (19.79%) | 0.0183943 (19.90%) |
| R03 | 0.0112577 (19.58%) | 0.0082296 (19.67%) | 0.0122888 (19.38%) | 0.0039948 (16.58%) | 0.0047922 (18.61%) | 0.0158629 (21.05%) |
| R04 | 0.0139867 (21.26%) | 0.0101103 (21.10%) | 0.0158206 (20.21%) | 0.0036132 (23.38%) | 0.0055075 (20.99%) | 0.0189480 (22.89%) |
| R05 | 0.0143798 (16.87%) | 0.0097216 (17.50%) | 0.0163741 (17.07%) | 0.0036818 (19.37%) | 0.0050118 (18.44%) | 0.0191113 (17.49%) |
| R06 | 0.0157045 (19.83%) | 0.0110850 (19.43%) | 0.0183487 (19.73%) | 0.0043362 (15.26%) | 0.0059010 (19.51%) | 0.0210575 (19.87%) |
| Pooled | 0.0136742 (19.50%) | 0.0096168 (19.38%) | 0.0155774 (19.12%) | 0.0038105 (18.94%) | 0.0051633 (19.13%) | 0.0184992 (20.07%) |

## Release evidence

audit.py parses the public and private task files, checks the identifier denylist, compares all 42 published thresholds with the hidden grader and generates PUBLIC-HANDOFF.md. runs-r1/frozen.sha256 identifies the scored code. The public file hashes include the Dockerfile. The task tree contains no control runs or provenance. Author attribution and the source notice stay with the private upstream records. The reported recovery and discrimination apply to the archived implementation and the listed controls. A new blind agent trial is still a separate test.
