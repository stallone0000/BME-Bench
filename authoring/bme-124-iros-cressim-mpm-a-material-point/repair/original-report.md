# Round 0 engineering report

## Scope and evidence

This task calibrates and replays a synthetic, embedded needle and driven thread span in a heterogeneous, relaxing tissue block. All measured performance below is from local ARM64 Docker runs. No frontier-model trial was conducted. The reference paper describes qualitative suturing, not the inverse experiment or clinical tolerances. The engine extension is a benchmark model of embedded drag with tracked instrument poses and effective inertia. It does not simulate tissue fracture, full flexible thread dynamics or patient outcomes.

The supplied paper and pinned source were read locally. PROVENANCE.md maps the operators. A trimmed CPU path is appropriate for deterministic 16³ grids with 576–720 material points and 24 markers. The engine uses the supplied quadratic weights, fused stress and momentum scatter, velocity and affine gather, deformation updates, elastic stress, arc and polyline distance queries and rigid impulse and torque accumulation. The original host math was corrected for column ordering and the gather for physical grid spacing. The private affine test checks an arbitrary nonsymmetric linear field. Recorded maximum error is 4.48e-8 or less. There are no scene, rendering, Unity, asset, CUDA or network requirements.

The three editable files implement stress history, simultaneous two-body contact and identification. The reference eliminates nodal velocities, solves the remaining 12 rigid degrees of freedom and returns individual impulses, including overlapping contacts. The verifier recovers final twists independently by conservation and checks the local contact law. Finite differences through the full 3-D trajectories feed a damped nonlinear fit. It aligns the two clocks separately and projects common marker translations and channel drifts out of the weighted residuals and sensitivities. Whole-vector robust weights vary during refinement. There are at most 99 full calibration rollouts per reference fit.

The first sensor pilot gave weak discrimination. The final generation models load-dependent sensor gain loss, pickup, background lock and registration jitter along with missing intervals. All final data were regenerated after the affine regression fix. Every specimen has its own crossed excitation, stiffness contrasts, radii, fractional relaxation and axial resistance. A second drive changes geometry, waveform and amplitude. The estimator sees only calibration. Fixed clean targets come from the same discretization as the benchmark, with no external experimental ground truth. The observer and independent affine test constrain consistency. Regeneration with verify-fixtures.sh is byte-identical.

## Execution

Run gate.sh for the entire build and gate. It uses the assigned local base, Docker build without network and fresh removed containers with two CPUs, no network, no GPU and a 2800 MiB memory and swap limit. Timing covers test.sh including the fresh static C++ build. Peak values come from cgroup memory.peak and include setup. Container root is retained. Only the compiled measurement subprocess is isolated in an empty filesystem with a nonprivileged identity. Digests cover the fixed host and the grader rebuilds it with the submitted three sources. A nominal replay exercises the forward path separately. A one-point interface smoke passed both before and after installation.

Image sha256:564cfa132592aca1ce3ff56084cf8e4112cb80e25ff4d7fdcb20763d454b0a9c arm64

| Run | Reward | Verifier seconds | Peak MiB | Outcome |
|---|---:|---:|---:|---|
| nop | 0.0 | 2.225 | 117.64 | Unchanged host fails contact balance |
| standalone_bypass | 0.0 | 2.987 | 485.79 | Separate predictor fits a record successfully, unmodified host fails contact balance |
| decoupled_or_static | 0.0 | 7.056 | 427.55 | Both tools treated as kinematic, fails finite-inertia balance |
| strong_competent_baseline | 0.0 | 24.653 | 501.36 | All six pooled limits exceeded |
| oracle1 | 1.0 | 26.563 | 501.52 | All checks passed |
| oracle2 | 1.0 | 18.603 | 501.46 | Identical score lines |

The 600 second verifier allows 22.59 times the slower clean run. The 120 second engineering target allows 4.52 times that run. GPU allocation and VRAM were zero. The build and run logs are adjacent. The standalone control places its fully built calibration predictor outside the collected paths. The kinematic control solves the overlapping nodal response under prescribed twists. The strong control uses the exact same full contact and stress solvers, alignment search, finite differences, drift and common-motion regression and damped box-constrained fit. It uses conventional componentwise Huber reweighting with an annealed threshold ending at 1.345 nominal standard deviations. It passes physical validation and fails on accuracy.

## Calibration

Each error is lower-is-better. Headroom is 100 × (limit − measured) / limit. The equivalent excess of the limits over the measured scores also falls within 15–24%. Worst means the maximum across the twelve separately checked cases. Both gates bind for every axis.

| Axis | Gate | Reference | Limit | Headroom | Strong |
|---|---|---:|---:|---:|---:|
| Tissue | mean | 0.01152382652 | 0.01405 | 17.98% | 0.0272882399 |
| Tissue | worst | 0.02149259805 | 0.0256 | 16.04% | 0.03859646546 |
| Interface | mean | 0.00168543494 | 0.00205 | 17.78% | 0.004886674621 |
| Interface | worst | 0.004751347157 | 0.00575 | 17.37% | 0.01786847042 |
| Linear impulse | mean | 0.0007838852254 | 0.000955 | 17.92% | 0.002073556954 |
| Linear impulse | worst | 0.002241825172 | 0.0027 | 16.97% | 0.003524726096 |
| Moment of impulse | mean | 0.0009930806443 | 0.00121 | 17.93% | 0.002505956212 |
| Moment of impulse | worst | 0.003142152207 | 0.00378 | 16.87% | 0.004975523294 |
| Marker velocity | mean | 0.002224965719 | 0.00271 | 17.90% | 0.004152957825 |
| Marker velocity | worst | 0.005688118385 | 0.00685 | 16.96% | 0.007692817586 |
| Deformation | mean | 0.005907828865 | 0.0072 | 17.95% | 0.01232478098 |
| Deformation | worst | 0.01154233674 | 0.01375 | 16.06% | 0.02127137831 |

Discrete checks pass in both reference runs. Each supplies ten finite in-box parameters and complete traces, with 12/12 nominal probe matches, 12/12 safe replay trajectories, zero out-of-grid particles, zero nonfinite outputs and zero balance violations. These are exact pass requirements with no permitted violation count. Numerical tolerances and safety intervals are specified in CONTRACT.md and are separate from the six quality axes.

The strong baseline violates at least one individual ceiling in 9/12 regimes and at least two in 6/12. IDs use zero-based data filenames. Tissue and deformation fail together in 0, 6, 9 and 11. All reference rows pass. For numeric rows see oracle1.log, oracle2.log and strong_competent_baseline.log.

| ID | Points | h (mm) | Relaxation (ms) | Needle / span mass (mg) | Strong violations |
|---:|---:|---:|---:|---|---|
| 0 | 600 | 1.18 | 0.32 | 28 / 15 | tissue, impulse, deformation |
| 1 | 576 | 1.235 | 0.67 | 10 / 24 | pass |
| 2 | 720 | 1.29 | 1.23 | 48 / 9 | tissue |
| 3 | 693 | 1.345 | 0.48 | 17 / 12 | pass |
| 4 | 600 | 1.4 | 0.32 | 8 / 11 | tissue, interface |
| 5 | 576 | 1.455 | 0.67 | 30 / 42 | tissue |
| 6 | 720 | 1.18 | 1.23 | 28 / 15 | tissue, interface, impulse, moment, velocity, deformation |
| 7 | 693 | 1.235 | 0.48 | 10 / 24 | impulse, moment |
| 8 | 600 | 1.29 | 0.32 | 48 / 9 | tissue |
| 9 | 576 | 1.345 | 0.67 | 17 / 12 | tissue, deformation |
| 10 | 720 | 1.4 | 1.23 | 8 / 11 | pass |
| 11 | 693 | 1.455 | 0.48 | 30 / 42 | tissue, deformation |

## Handoff

PUBLIC-HANDOFF.md enumerates the public digest set, private-files.sha256 the remaining task files. Preserve UPSTREAM-LICENSE with the complete source distribution. The named notice stays outside the internal blinded evaluation view. No claims about external distribution clearance or model success rates are made.
