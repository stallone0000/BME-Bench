# Round 1 engineering report

## Scope

T06_CPS, physics-robotics, ARM64 CPU, one posterior implementation. I read the Round 0 B report before editing. Its verifier is the starting point for this round. Its old B and C verdicts cover the archived task only. The current tests are Role A evidence pending independent review.

The upstream map remains in PROVENANCE.md. The checkout at 7a4b8a20f4c5d7451bf5cdba367bed311d0b5d3c and the frozen starter retain seven AST-identical definitions. The heart-rate dependent phase warp and ODE supply a periodic bank. Spiral convolution supplies the spatial fields. The same decoder reconstructs both ventricles from a submitted subject code. Two upstream error routines and the arc-length routine are on the evaluation path. The calibration, paired acquisition model and limits are synthetic engineering choices. They make no claims about clinical accuracy, measured MR data or training a model from the paper. No extra assets, network or accelerators are needed.

## Structural changes

* The contour tracker blends a second, signed temporal offset into each slice. Its restart is unreported. Clock error and view sharing can produce similar apparent delay. The contour channel retains the breath-hold basis, correlated radial errors, angular shadows, coherent jumps, arc shifts and intermittent contour loss.
* An oblique displacement-encoding stream has independent packet boundaries, subtraction polarities, offset changes, spatial phase ramps, missing components, ghosts and wraps. Both channels observe one latent motion on six shared clocks. Absolute pose from the tracker cannot be used as encoded displacement. Reference offsets and slope errors can mimic global shortening and torsion. No packet or regime labels enter inference.
* The private estimator first uses contour information to obtain motion and clock estimates with correlated radial errors and slice-specific pose. It uses them to compare unobserved reference changes and polarities on circular data. The phase update alternates that comparison with joint estimation of motion, clocks, reference terms and spatial gradients, using component and frame residuals. The tracker blend is treated as an initialization error. No target, regime ID, generator code or seed is used by the estimator.
* Six objectives compete for the same code and clocks. Suppressing timing variation smooths the acceleration but shifts the recovered trigger and ejection trajectory. A phase ramp traded against radial shortening changes volume. Angular corrections change face normals. Through-plane common motion competes with reference shifts and changes longitudinal strain. Independent hard ceilings apply to all 12 regime means as well as to pooled performance.
* All 128 bank intervals include an exact quadratic minimum test for each triangle's projected oriented area, including the periodic seam. This catches mid-interval collapse even when both endpoints pass. This is a local orientation test, with no claim of global collision detection. The 32-phase volume and EF checks, clock constraints and memory cap remain. The data are available offline as a complete beat.
* There are 960 subjects, five auxiliary physical and interface checks and six out-of-order repeats per suite. The verification timeout is 960 s, including at most 900 s in the submission subprocess. The agent budget remains 3600 s. The public smoke covers one clean interface call. Auxiliary cases have no separate accuracy thresholds. All six scored errors and all gates are in CONTRACT.md. The driver validates every call, copies predictions to float64, and passes predictions back as JSON. Parent-side scoring uses frozen reference sources. The isolation checks are correctness checks within the benchmark container.

## Checks

The Docker audit in r1/locked/audit.log verified upstream equality, Euler characteristic 2 for each closed mesh, opposite directed edge pairs, phase coverage and bounds, orthonormal encoding, self error, clock centering, a known 2 mbeat offset, continuous versus dense orientation minima and an explicit between-knot collapse. The release scan in r1/anonymity.log uses the benchmark's BME-Bench author schema in place of the two NetBench TOML checks. PUBLIC-HANDOFF.md contains only public information. The MIT notice is intact.

## Threshold and sample size checks

I enlarged the 30-subject pilot to 60 per regime. The initial held-out draw (197884057) passed all checks but had 25.108% worst-position and 25.809% worst-acceleration slack. After a stricter regime limit pass the next held-out draw (1465173871) passed with 27.939% worst-volume slack. Its 0.128989 mL and development's 0.147617 mL could not both fit the requested margin band with any one ceiling. Both draws are retained as calibration evidence.

I therefore increased combined-stress sampling from 60 to 300 independent examinations. This gives the most variable group more precision. Every subject has equal weight, so combined stress contributes 31.25% of the pooled result. I set the limits using previous cohort estimates with this weighting, retained the same solution and added verification time in proportion to the number of subjects. The final freeze in r1/locked/final.sha256 precedes a newly drawn independent seed in r1/locked/unseen.seed. All earlier 360- and 720-case logs outside locked are exploratory except for the archived replay. The stated margins describe observed suites, with no guarantee of identical margins for arbitrary future cohorts.

## Reference results

Each run used the requested ARM64 image tag, --rm, two CPUs, the four thread caps at 2, a 3 GiB cgroup and disabled networking. Times include container startup, installation, smoke and verification. Candidate times include interpreter startup. Peak is recorded for the entire cgroup. The candidate also passed the 3072 MiB RSS check. The repeat pairs have identical unrounded scores across all 72 regime cells and zero physical violations. Each run passed all 92 checks.

| Log stem | Seed | Reward | Wall s | Candidate s | Peak MiB | 960 s / wall |
|---|---:|---:|---:|---:|---:|---:|
| locked/dev | 1823041 | 1.0 | 133 | 98.951 | 1051.1 | 7.22× |
| locked/dev_repeat | 1823041 | 1.0 | 112 | 84.01 | 1053.6 | 8.57× |
| locked/blind | 1584511046 | 1.0 | 142 | 107.594 | 1055.4 | 6.76× |
| locked/blind_repeat | 1584511046 | 1.0 | 111 | 77.524 | 1053.8 | 8.65× |

Headroom is 100 × (1 − error / ceiling) in percent. Worst uses the maximum regime mean separately for each metric. Every individual regime must pass. Values below are rounded for display.

| Scope | Position | Normal | Acceleration | Volume | Strain | Timing |
|---|---:|---:|---:|---:|---:|---:|
| Pooled limit | 0.041 | 0.1135 | 0.00765 | 0.14 | 0.047 | 2.04 |
| locked/dev Pooled | 0.03314071 | 0.09201551 | 0.006091146 | 0.1132873 | 0.03819833 | 1.657458 |
| Margin % | 19.169 | 18.929 | 20.377 | 19.081 | 18.727 | 18.752 |
| locked/blind Pooled | 0.03258966 | 0.09130195 | 0.006047672 | 0.1091611 | 0.03719031 | 1.623498 |
| Margin % | 20.513 | 19.558 | 20.945 | 22.028 | 20.872 | 20.417 |
| Worst limit | 0.0515 | 0.143 | 0.00934 | 0.175 | 0.0592 | 2.45 |
| locked/dev Worst | 0.04261499 | 0.1171829 | 0.007709797 | 0.14618 | 0.04974853 | 2.081341 |
| Margin % | 17.252 | 18.054 | 17.454 | 16.469 | 15.965 | 15.047 |
| locked/blind Worst | 0.04116513 | 0.1152607 | 0.007408049 | 0.1390084 | 0.04777909 | 2.034907 |
| Margin % | 20.068 | 19.398 | 20.685 | 20.567 | 19.292 | 16.943 |

## Adversarial controls

The five workspace edits in the successful trajectory were replayed on the archived starter. See a-controls/r0_winner/README.md for source and result hashes. The untouched replay scored 1.0 under archived tests and matched the original pooled and maximum metrics plus each of the 72 reported regime errors. Round 1 uses that same file and entry point. Its two-array answer remains legal.

| Control | Log stem | Reward | Passed checks | Failing regimes | Wall s |
|---|---|---:|---:|---:|---:|
| r0_winner | locked/r0_winner | 0.0 | 14/92 | 12 | 204 |
| strong_competent_baseline | locked/strong_competent_baseline | 0.0 | 14/92 | 12 | 117 |
| decoupled_or_static | locked/decoupled_or_static | 0.0 | 14/92 | 12 | 25 |
| standalone_bypass | locked/standalone_bypass | 0.0 | 6/7 | No posterior | 17 |
| nop | locked/nop | 0.0 | 6/7 | No posterior | 15 |
| full_huber | locked/full_huber | 0.0 | 43/92 | 12 | 104 |

| Scope | Position | Normal | Acceleration | Volume | Strain | Timing |
|---|---:|---:|---:|---:|---:|---:|
| r0_winner pooled | 0.2514428 | 0.3026111 | 0.03633501 | 1.214312 | 0.380322 | 17.89638 |
| strong_competent_baseline pooled | 0.1333572 | 0.3517484 | 0.01991936 | 0.5111277 | 0.1412079 | 6.468753 |
| decoupled_or_static pooled | 0.7899455 | 1.614933 | 0.109256 | 2.453885 | 0.9919729 | 30.32994 |
| full_huber pooled | 0.06013769 | 0.1229997 | 0.01099536 | 0.1970724 | 0.07651437 | 3.953465 |

On all 960 subjects both the old winner and the upgraded baseline met the interface, repeatability and physical checks. Each failed all 72 regime and six pooled comparisons. This is a numerical failure with valid decoded surfaces. The raw per-regime numbers are in the summary.regimes field of each JSON result.

The old winner uses joint clock and code inference, robust arc and jump handling, pose and radial marginalization, and physical repair. It has no phase likelihood and treats temporally shared views as instantaneous. The upgraded baseline handles both streams, circular packet selection, polarity, packet references, wrapped residuals, robust phase ghosts, centered clocks and both ventricles. It uses a spatially constant background within a packet. The additional full_huber control also estimates the spatial gradients. It uses a conventional annealed Huber likelihood for wrapped residuals, leaving component and slice-frame corruption in a single error model. The decoupled control fits a regularized motion model per chamber at nominal time. The standalone implementation exercises its own smoke path successfully but leaves the required posterior unimplemented. The no-op leaves the starter untouched.

## Reproduction

From this directory, rebuild with the exact tag before running the private scripts. Each invocation copies the tests into a disposable container. A numeric seed substitutes only MASTER_SEED in that copy. Log stems below can be changed to avoid overwriting evidence.

```bash
docker build -t bmebench-a-bme-318-medicalimage-a-latent-ode-approach:r1 ../../tasks/bme-318-medicalimage-a-latent-ode-approach/environment
r1/audit.sh
r1/run.sh archived_recheck archived r0_winner
r1/run.sh dev_recheck default oracle
r1/run.sh blind_recheck 1584511046 oracle
r1/run.sh r0_winner_recheck default r0_winner
r1/run.sh strong_competent_baseline_recheck default strong_competent_baseline
r1/run.sh decoupled_or_static_recheck default decoupled_or_static
r1/run.sh standalone_bypass_recheck default standalone_bypass
r1/run.sh nop_recheck default nop
r1/run.sh full_huber_recheck default full_huber
docker rmi -f bmebench-a-bme-318-medicalimage-a-latent-ode-approach:r1 || true
```

Full reports, rewards, timings and frozen hashes are in r1/. The assertions in r1/report.py compare public limits, verifier constants, full precision regime means, timing and repeatability. No external solver was run for Round 1. Role B should review and test independently.
