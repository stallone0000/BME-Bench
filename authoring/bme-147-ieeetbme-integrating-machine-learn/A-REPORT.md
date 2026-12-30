# Role A repair verification for bme-147-ieeetbme-integrating-machine-learn

The repaired oracle passed all 31 checks on each of four 16-trial suites twice. Harbor 0.28.0 on the Role B fixtures returned **1.0** for the oracle and **0.0** for nop. All three Harbor jobs completed without errors. This is offline verification against synthetic walking trajectories. It does not establish accuracy in patients.

## Physical system and repair

The solver installs replacements in the cleaned package and runs its normal CLI and API. The full paper and code mapping is in [PROVENANCE.md](PROVENANCE.md). The four frozen sources and model files match the original verifier hashes. The first B trial recorded 1 foot optimization, 1 checkpoint load, 163 neural forward calls, 1 multibody model creation, 1 CasADi solver creation and 1188 muscle model initializations. The verifier traces mandatory components on every trial.

1. Resolve ordinary, study and offset-removed names independently for each landmark, including pelvis, heel and toe landmarks. Refine vertical drift with the upstream PyTorch foot optimizer. Use the signed world-frame treadmill correction for relative velocity and heading. Section 2.1 requires the vector for every treadmill trial. Physics checks also read it directly from the trial input.
2. The neural COP rollout and force tracker share a clearance mask. Weak airborne forces can be rejected. Stronger leakage requires sustained absent COP support, and loaded impacts survive clearance lag. COP interpolation uses supported samples. At the original reg06 failure, node 8, the right vertical load now measures 219 N against 195 N truth, with horizontal COP about (−227, 184) cm against (−226, 183) cm. See repair/smoke.log.
3. Marker Jacobians refine the joint track. Robust mesh fitting of 3D force samples and vertical impulse calibration retain rapid braking. The 23-DOF trapezoidal tracker couples first-order effort, passive MTP mechanics, twelve smooth contact spheres and root residuals. It uses unexpanded CasADi functions and limited-memory IPOPT with 145 iterations and an optional 85-iteration continuation when nonlinear force or residual checks warrant it. A continuation must improve physical fit and preserve foot clearance. This is a bounded estimate. Global optimizer convergence is not assumed.
4. Recompute recursive Newton–Euler dynamics and solve a bounded QP for 18 muscle groups using the fiber force curves. Joint loads and KAM come from the simulated reactions and muscle forces. The independent verifier recomputes forces, COP, moments, equilibrium, JCF and MCF from submitted trajectories and activations.

### Role B regression cases

| Case | vGRF (%BW) | COP (cm) | Moment (%BW·ht) | JCF (BW) |
|---|---|---|---|---|
| reg06 | 2.68629 | 1.82118 | 0.35909 | 0.1659 |
| reg07 | 1.38009 | 0.54321 | 0.40037 | 0.18264 |
| reg08 | 1.38019 | 1.25797 | 0.37403 | 0.19942 |

The two heading cases exercise the two suffixed TRC exports. The additional Docker regression in repair/aliases passed all 81 combinations of the four foot labels and all six duplicate priority orders. Both stress batches also use mixed suffixes within files. No changes were made to B's 16 input or truth sets. Pre-repair hashes of all 16 ground-truth archives are in repair/gt.sha256.

## Calibration and generalization

Six competing axes cover force, COP, posture, moments, dynamic consistency and joint loading. Ten pooled thresholds and seven existing per-regime thresholds tightened. Pooled peak MCF stayed at 0.330 BW. The two added per-regime peak limits protect individual KAM and MCF impacts. The physical tolerances and all 31 checks remain in force. The verifier also enforces float64 output and rejects nonfinite changes in the CLI repeat. Five-decimal rounding occurs on each trial metric for pooling and again on the mean. Individual ceilings use unrounded metrics. The tables show recorded values with percentage headroom, computed as 100 × (1 − value / ceiling).

Across the four suites, the most demanding observed value for each of the 20 limits has **15.12% to 20.08%** headroom. Every suite clears every limit by at least 15%. Individual suites differ. Some nonlimiting cells exceed 28%, including B's pooled vertical force and kinematics. The binding B checks include pooled ten-moment error and the individual COP, KAM and peak MCF limits. The two tables expose the full distribution. The classical column is in metric units.

### Pooled means

| Metric | Limit | B | Dev | Stress 147 | Stress 148 | Classical on B |
|---|---|---|---|---|---|---|
| vgrf_mae_bw | 3.36 | 1.86533 (44.5%) | 2.72276 (19.0%) | 2.54164 (24.4%) | 2.67207 (20.5%) | 2.9261 |
| grf_3d_mae_bw | 2.0 | 1.50761 (24.6%) | 1.69763 (15.1%) | 1.58292 (20.9%) | 1.66369 (16.8%) | 2.29043 |
| cop_2d_mae_cm | 1.9 | 1.20531 (36.6%) | 1.31939 (30.6%) | 1.21135 (36.2%) | 1.55641 (18.1%) | 5.45563 |
| ik_rms_deg | 1.81 | 0.98642 (45.5%) | 1.48157 (18.1%) | 1.43252 (20.9%) | 1.40438 (22.4%) | 1.54923 |
| moment_10dof_mae_bwht | 0.481 | 0.37128 (22.8%) | 0.36582 (23.9%) | 0.37018 (23.0%) | 0.40815 (15.1%) | 0.69668 |
| kam_peak_err_bwht | 0.425 | 0.27089 (36.3%) | 0.29008 (31.7%) | 0.34679 (18.4%) | 0.34386 (19.1%) | 0.48189 |
| pelvis_res_force_n | 3.0 | 1.85041 (38.3%) | 2.47078 (17.6%) | 2.17353 (27.5%) | 2.32843 (22.4%) | 3.26161 |
| pelvis_res_moment_nm | 0.525 | 0.20334 (61.3%) | 0.42715 (18.6%) | 0.25015 (52.4%) | 0.33864 (35.5%) | 0.32148 |
| jcf_mean_mae_bw | 0.3 | 0.19842 (33.9%) | 0.21052 (29.8%) | 0.22032 (26.6%) | 0.24612 (18.0%) | 0.43425 |
| mcf_mae_bw | 0.224 | 0.15791 (29.5%) | 0.17041 (23.9%) | 0.16881 (24.6%) | 0.18602 (17.0%) | 0.23127 |
| mcf_peak_err_bw | 0.33 | 0.19033 (42.3%) | 0.15186 (54.0%) | 0.27186 (17.6%) | 0.19882 (39.8%) | 0.41228 |

### Largest individual errors

| Metric | Limit | B | Dev | Stress 147 | Stress 148 | Classical on B |
|---|---|---|---|---|---|---|
| mcf_peak_err_bw | 1.35 | 1.06747 (20.9%) | 0.68171 (49.5%) | 1.11526 (17.4%) | 0.72574 (46.2%) | 1.79119 |
| kam_peak_err_bwht | 1.55 | 1.24043 (20.0%) | 0.96392 (37.8%) | 0.93980 (39.4%) | 1.17178 (24.4%) | 2.61246 |
| vgrf_mae_bw | 6.1 | 2.90595 (52.4%) | 4.15348 (31.9%) | 4.65426 (23.7%) | 4.93994 (19.0%) | 4.89777 |
| cop_2d_mae_cm | 3.35 | 2.56371 (23.5%) | 2.21167 (34.0%) | 2.04167 (39.1%) | 2.73865 (18.2%) | 12.73461 |
| moment_10dof_mae_bwht | 0.74 | 0.44303 (40.1%) | 0.59904 (19.0%) | 0.50798 (31.4%) | 0.54854 (25.9%) | 1.18511 |
| pelvis_res_force_n | 8.0 | 4.35694 (45.5%) | 4.18862 (47.6%) | 4.42971 (44.6%) | 6.39380 (20.1%) | 6.31985 |
| pelvis_res_moment_nm | 3.2 | 0.69365 (78.3%) | 2.56854 (19.7%) | 1.02590 (67.9%) | 1.20170 (62.4%) | 2.13869 |
| jcf_mean_mae_bw | 0.45 | 0.26832 (40.4%) | 0.31441 (30.1%) | 0.36559 (18.8%) | 0.34098 (24.2%) | 0.82049 |
| mcf_mae_bw | 0.39 | 0.23305 (40.2%) | 0.24996 (35.9%) | 0.29691 (23.9%) | 0.31591 (19.0%) | 0.3235 |

### Physical and discrete requirements

The extrema below cover 64 distinct trials and their repeats. Diagnostics in the JSON files are rounded to six decimal places, so displayed zeros include values below display precision.

| Physical check | Observed bound | Requirement |
|---|---|---|
| All keys, shapes, finite float64, grid | pass on all trials | 16 arrays, grid error ≤ 1e−6 s |
| Maximum trapezoidal defects | 0.0 / 0.0 | 0.005 / 0.1 |
| Force and residual force mismatch (N) | 0.0 / 0.0 | ≤ 2.5 each |
| Moment and residual moment mismatch (Nm) | 0.0 / 0.0 | ≤ 1.2 each |
| Mean COP mismatch (cm) | 0.0 | ≤ 0.8 |
| Minimum knee angle (rad) | 0.01 | ≥ −0.05 |
| Minimum foot height (m) | 0.004633 | ≥ 0 |
| Activation range | 0.01 to 1.0 | 0.009 to 1.001 |
| JCF / MCF mismatch (N) | 0.0 / 0.0 | ≤ 2.5 each |
| Equilibrium RMS (Nm) | 4e-05 | ≤ 8 |
| Eroded swing vertical force (N) | 3.488212 | ≤ 35 |
| CLI / API max difference | 0 | ≤ 1e−6 |
| Frozen assets and call trace | pass | all mandatory |


## Docker and Harbor verification

The Linux ARM64 image ran as UID 0 and was built with the authorized base using the single dev tag bmebench-a-bme-147-ieeetbme-integrating-machine-learn:dev. The runner starts a fresh offline container with --rm, two CPUs, 3 GiB of memory and no extra swap. It applies the specified installation script then invokes /tests/test.sh. A spawned worker evaluates alternating trials while the parent handles the others. Scores are reduced in manifest order. Serial testing under host contention ranged from 150.49 to 184.36 s in two four-way batches. Each final trajectory digest also matches the earlier serial result. Digest comparison covers the raw bytes of every float64 array in every trial. The CLI repeat and API agree exactly.

| Suite | Checks twice | Seconds, run 1 / 2 | Max RSS GiB | Max cgroup GiB | Identical trajectories |
|---|---|---|---|---|---|
| B | 31/31 | 83.597 / 65.771 | 0.8268 | 1.406 | 16/16 |
| Dev | 31/31 | 74.555 / 63.626 | 0.8212 | 1.413 | 16/16 |
| Stress 147 | 31/31 | 71.556 / 66.414 | 0.8213 | 1.407 | 16/16 |
| Stress 148 | 31/31 | 67.799 / 67.201 | 0.8214 | 1.408 | 16/16 |

The table reports two consecutive direct Docker runs on the performance cores with a two-CPU quota. These eight runs range from 63.63 to 83.60 seconds. The earlier unrestricted runs under concurrent load took 142.82 s on B and 162.574 s on Dev. Both scored 31/31 and matched the same trajectory hashes. Harbor verified B twice with default scheduling in 128.097 and 85.87 s, with at most 0.8236 GiB peak RSS. Nop passed 2/31 in 9.243 s. The Docker runner sets CPU affinity to 5–9 and 15–19 for these paired timing runs. The four controls used unrestricted placement. The 120 s runtime target is sensitive to host contention. The 900 s verifier budget gives 5.54× the slowest final oracle time. Peak container memory is measured directly via memory.peak in Docker. Process RSS is the maximum reported across the verifier and children.

B uses the unchanged independent hidden trials, Dev uses the original A trajectories, and Stress 147 and 148 use fresh seeds 20261230147 and 20261230148. Both vary anthropometry, speed, world frame, marker exports and measurement noise. The independent stress data informed ceiling calibration. The solver reads only trial inputs, package code and model assets. It never branches on trial identifiers, scores or seeds.

An exploratory generation for 147 produced a 4.245 BW impact with a flight gap in the high-KAM walking regime. An early solver failed on that pilot. The raw pilot and its score remain in repair/fresh and repair/experiments/v3f. For both stress batches, the truth generator requires each foot's peak vertical force to lie strictly between 0.65 and 1.8 BW. On a violation it restores nominal anthropometry and speed for that regime and solves again with the same heading, pathology and observation seed. This affected 147 R12 and 148 R07 and R09. No regimes were dropped. This rule applies only to new phantom generation and never to candidate output, Dev or B.

## Wrong controls

The four scripts are in a-controls. The untouched workspace fails the entry path. Standalone omits the required biomechanical stages. The ML-augmented inverse dynamics control uses the repaired front end and muscle solver with external loads and no coupled tracking. Bypass and decoupled fail the required call trace. Their uninstrumented follow-up trials in the earlier serial check also failed all 16 regimes. Missing metrics count as failed checks. The private check_control.py comparison verifies all five installed comparator modules against b-controls/run_controls.py. The classical control reproduces B's full four-stage quadratic tracking and bounded muscle solver, including units, suffixes, treadmill and heading corrections. It passes all physical invariants and fails 10 regimes, including 6 with multiple breaches. It also misses 8 pooled requirements. Three discriminating means were cop_2d_mae_cm 5.45563, moment_10dof_mae_bwht 0.69668, jcf_mean_mae_bw 0.43425.

| Control | Reward | Checks | Regimes failed | Pooled failed | Seconds | RSS GiB | Cgroup GiB |
|---|---|---|---|---|---|---|---|
| Untouched | 0.0 | 2/31 | 16 | 11 | 6.565 | 0.611 | 0.713 |
| Standalone | 0.0 | 3/31 | 16 | 11 | 8.987 | 0.6071 | 0.798 |
| ML with external inverse dynamics | 0.0 | 3/31 | 16 | 11 | 39.701 | 0.7687 | 1.291 |
| Classical coupled | 0.0 | 13/31 | 10 | 8 | 137.776 | 0.9959 | 1.846 |


| Regime | Classical per-regime breaches |
|---|---|
| reg04 | cop_2d_mae_cm |
| reg05 | mcf_peak_err_bw, kam_peak_err_bwht, cop_2d_mae_cm, moment_10dof_mae_bwht, jcf_mean_mae_bw |
| reg06 | cop_2d_mae_cm, moment_10dof_mae_bwht, jcf_mean_mae_bw |
| reg07 | moment_10dof_mae_bwht, jcf_mean_mae_bw |
| reg08 | cop_2d_mae_cm |
| reg09 | moment_10dof_mae_bwht, jcf_mean_mae_bw |
| reg10 | moment_10dof_mae_bwht, jcf_mean_mae_bw |
| reg11 | cop_2d_mae_cm, jcf_mean_mae_bw |
| reg13 | cop_2d_mae_cm |
| reg14 | cop_2d_mae_cm |


## Reproduction and integrity

Run from repair after building the image. For B and Dev the initial runs used default placement. The two performance-core repeats use ./run final/blind2 /sol_ro/solve.sh hidden and ./run final/dev2 /sol_ro/solve.sh dev, then the same commands with suffix 3. The fresh inputs can be generated with ./generate pilot_checked 20261230147 and ./generate stress 20261230148. Run ./pair final/pilot pilot_checked and ./pair final/stress stress. Each control uses ./run final/NAME /controls/SCRIPT.sh. Harbor jobs used ./harbor_run nop, ./harbor_run oracle and ./harbor_run oracle oracle_repeat. Results and logs are in repair/final/jobs. Each Docker verification directory under repair/final contains results.json, reward.txt and log. Run python3 audit.py while the image exists to reproduce [PUBLIC-HANDOFF.md](PUBLIC-HANDOFF.md). All public files and archive members were scanned for provenance and private identifiers.

* Solver SHA-256 `adc8b799f29305ffbc66f7f17b4f0732f9f560eb96d5ad75e3ce5c8d127eb1f2`
* Verifier SHA-256 `50afe987951ed8fe84febdced9cca18f8bc34acab45d5975c7036ec39800dc7a`
* Public manifest SHA-256 `11145b7d94e75ed667cdfbc6ae6b59ac25b79fba0b2badb10121802844a3c135`
