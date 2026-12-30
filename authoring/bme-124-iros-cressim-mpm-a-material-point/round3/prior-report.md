# Embedded suture calibration repair

## Frozen counterexample

Role B measured relative deformation error 0.011787598258969656 on replay 6. The independent executable reproduced 0.01178765649143889 from the recorded fit. The required upper bound for release is 0.0116875. The estimator previously used a Cauchy weight on each whitened vector. High-load gain losses and background locks could still influence the joint estimates of sensor drift, registration and material and interface parameters. After the change in solution/identify.cpp, if z is mean squared whitened residual divided by scale squared, the new weight is 1/(1+z+0.002z²). This keeps local sensitivity and attenuates the largest residuals faster. All readings use the same rule, with no specimen or replay branches.

The development pilots compared residual weighting functions on all twelve records. The smallest quartic correction tested met the release band. Larger corrections gave excessive slack. See round2/pilot.log and round2/refine.log. No change to source restrictions, measurements, scores, ceilings, forward operators or graded data. The task tests still match b-controls/independent/freeze.sha256. At nine iterations the first stress panel passed with 17.90% pooled tissue margin. Unrestricted extension to twelve iterations raised the fresh margin, but moved the development fit on specimen 6 far enough to fail the tissue limit. The final estimator retains nine main iterations and permits up to three local refinement steps within a Euclidean radius of 0.01 in box-normalized coordinates. It discards the refinement if this radius is exceeded. The same rule applies to all records. The original small-step stop remains active. See round2/initial and round2/unbounded for the intermediate runs. Both panels were rerun without replacing any cases. The first stress panel therefore also informed the stopping budget. The prior authoring history is in round2/prior-report.md.

The repaired fit scores 0.01145541994759477 on the same replay, leaving 16.6879% headroom. Role B’s separate forward implementation scores 0.011455400539717867 with the repaired parameters (round2/reproduce.log).

## Physical execution and contract audit

PROVENANCE.md maps the original solver and geometry files to the paper. The fixed CPU host calls quadratic 3-D scatter and affine gather on a 16³ grid, updates particle positions and finite deformation, and projects nodes onto the finite arc and connected strand. The editable stress law carries one relaxing history per particle. The contact implementation eliminates nodal velocities and solves a shared 12-dimensional system for both rigid twists. Every fit simulation uses these operators, with the independent observer checking the final impulse law. Calibration searches both clock shifts, profiles registration and drift and uses bounded damped Gauss–Newton with simulated sensitivities. The host replays the fitted parameters on a different drive.

The public contract pins coordinate and matrix conventions, start and end sampling, clock sign and edges, whole-record access, stencil boundaries, tip exclusions and segment ties, noise and missing observations, error denominators and all twelve thresholds. One single-particle smoke checks the interface. PUBLIC-HANDOFF.md contains the public digests and anonymity audit. No model trial was run.

## Test design

Dev is the frozen twelve-specimen Role B suite with six pairs of drive perturbations. The first stress panel (unseen) uses new independent calibration, specimen, noise and transfer seeds. The separate forward solver generates the acquisitions and truth. Before grading, the design script stratifies by acquisition settings and uses local propagation of errors from known parameters and clocks to qualify excitation and conditioning. This approximation shares the estimator's vector noise model. It never calls identify. The 384 new acquisitions and 1344 alternate drives were generated without access to fitted parameters. The design targets 79% of each ceiling with one case per stratum. The results describe calibrated stress tests. They do not estimate performance on arbitrary independent draws. All twelve records are retained after freezing. Run bash round2/design/rebuild.sh to regenerate the panel with the independent executable. See round2/design/design.log, round2/unseen.sha256 and round2/design/ for the selection, seeds and scripts.

The blind panel was generated separately after locking the final solution hashes in round2/locked.sha256. It uses a disjoint random seed stream for 480 candidate acquisitions and a separate stream for alternate replay rigs. The same qualification procedure applies. No blind solver output enters selection. See round2/validation/rebuild.sh, round2/validation/design.log and round2/blind.sha256.

An auxiliary nine-iteration drive-only pilot reused the earlier stress acquisitions with independently modulated velocities. It passed 103/103. Its pooled moment margin was 24.55% and maximum linear and moment margins were 24.69% and 27.92%. This pilot is reported separately because the acquisitions had already been used. See round2/fresh-results.

## Docker verification

ARM64 CPU, two CPUs per verification, offline, 2800 MiB cgroup cap, no GPU. Elapsed time includes compilation. Each run has one build, twelve nominal replays, twelve fits with transfer, 72 individual limits and six pooled limits. Blocked checks count as failures. IDs are zero based.

| Suite | Implementation | Reward | Pass | Fail | Time s | Peak MiB | Specimens failing at least two axes |
|---|---|---:|---:|---:|---:|---:|---|
| dev | decoupled_or_static | 0.0 | 1 | 102 | 15.46 | 426.26 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 |
| dev | nop | 0.0 | 1 | 102 | 4.69 | 116.43 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 |
| dev | oracle1 | 1.0 | 103 | 0 | 24.94 | 500.07 | — |
| dev | oracle2 | 1.0 | 103 | 0 | 18.72 | 499.89 | — |
| dev | standalone_bypass | 0.0 | 1 | 102 | 1.87 | 492.60 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 |
| dev | strong_b | 0.0 | 76 | 27 | 60.71 | 574.46 | 0, 4, 6, 7, 9, 11 |
| dev | strong_competent_baseline | 0.0 | 78 | 25 | 49.22 | 500.02 | 0, 4, 6, 9, 11 |
| unseen | oracle1 | 1.0 | 103 | 0 | 23.48 | 499.50 | — |
| unseen | oracle2 | 1.0 | 103 | 0 | 18.61 | 499.63 | — |
| unseen | strong_competent_baseline | 0.0 | 63 | 40 | 25.16 | 499.69 | 1, 2, 3, 4, 6, 7, 9, 10, 11 |
| blind | oracle1 | 1.0 | 103 | 0 | 42.75 | 499.71 | — |
| blind | oracle2 | 1.0 | 103 | 0 | 45.86 | 499.67 | — |

The slowest of six oracle checks used 45.86 seconds, giving 13.08× timeout headroom. The starter and separate executable leave the graded contact path unsolved. The prescribed-twist control omits shared reaction feedback. All three fail contact validation. The two strong controls use full physics with scalar Huber weighting, clock alignment, nuisance regression and bounded parameter updates. strong_b retains the earlier blind implementation. Both pass the twelve nominal checks and complete all fits.

## Oracle errors and headroom

| Suite | Axis | Mean limit | Mean | Margin | Single limit | Maximum | ID | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | tissue | 0.01405 | 0.01125953673 | 19.861% | 0.0256 | 0.02103366182 | 9 | 17.837% |
| dev | interface | 0.00205 | 0.001621169057 | 20.919% | 0.00575 | 0.004670150781 | 6 | 18.780% |
| dev | linear | 0.000955 | 0.0007576656904 | 20.663% | 0.0027 | 0.002166580617 | 6 | 19.756% |
| dev | moment | 0.00121 | 0.0009573293779 | 20.882% | 0.00378 | 0.00294185773 | 6 | 22.173% |
| dev | marker | 0.00271 | 0.002199709552 | 18.830% | 0.00685 | 0.00560539707 | 6 | 18.169% |
| dev | deformation | 0.0072 | 0.005726742613 | 20.462% | 0.01375 | 0.01145541995 | 6 | 16.688% |
| unseen | tissue | 0.01405 | 0.01139583447 | 18.891% | 0.0256 | 0.02089782036 | 8 | 18.368% |
| unseen | interface | 0.00205 | 0.001610939834 | 21.418% | 0.00575 | 0.004534830673 | 1 | 21.133% |
| unseen | linear | 0.000955 | 0.0007499240972 | 21.474% | 0.0027 | 0.00214471635 | 4 | 20.566% |
| unseen | moment | 0.00121 | 0.0009488524371 | 21.582% | 0.00378 | 0.002938806935 | 9 | 22.254% |
| unseen | marker | 0.00271 | 0.002121675462 | 21.709% | 0.00685 | 0.005504239593 | 0 | 19.646% |
| unseen | deformation | 0.0072 | 0.0057803143 | 19.718% | 0.01375 | 0.01098714313 | 3 | 20.094% |
| blind | tissue | 0.01405 | 0.01106935581 | 21.215% | 0.0256 | 0.02126692158 | 9 | 16.926% |
| blind | interface | 0.00205 | 0.001611067282 | 21.411% | 0.00575 | 0.004516215952 | 10 | 21.457% |
| blind | linear | 0.000955 | 0.0007624452682 | 20.163% | 0.0027 | 0.002163692427 | 4 | 19.863% |
| blind | moment | 0.00121 | 0.0009719366779 | 19.675% | 0.00378 | 0.00300893808 | 1 | 20.398% |
| blind | marker | 0.00271 | 0.002130607099 | 21.380% | 0.00685 | 0.005472700802 | 9 | 20.107% |
| blind | deformation | 0.0072 | 0.005629559446 | 21.812% | 0.01375 | 0.01087128481 | 3 | 20.936% |

The blind panel cleared the 15% release floor on every metric. All six pooled margins and both deformation margins met the 18–24% target. Maximum tissue error on specimen 9 left 16.93%, below that higher target. No refitting or replacement followed the blind check.

All three pairs match exactly after excluding execution times. Each run passed all 103 checks. The determinant interval is [0.65, 1.45].

For dev, the recovered determinant range was [0.9059181809, 1.097040176]. Maximum nominal discrepancy divided by tolerance was 0.

For unseen, the recovered determinant range was [0.9144046903, 1.089732647]. Maximum nominal discrepancy divided by tolerance was 0.

For blind, the recovered determinant range was [0.9196107984, 1.090025306]. Maximum nominal discrepancy divided by tolerance was 0.

## Strong control failures on the frozen suite

| Control | Axis | Pooled error | Maximum | Failed specimen IDs |
|---|---|---:|---:|---|
| strong_competent_baseline | tissue | 0.0272882399 | 0.03859646546 | 0, 2, 4, 5, 6, 8, 9, 11 |
| strong_competent_baseline | interface | 0.004886674621 | 0.01786847042 | 4, 6 |
| strong_competent_baseline | linear | 0.002061895901 | 0.003528228234 | 0, 6, 7 |
| strong_competent_baseline | moment | 0.002497146457 | 0.004934669303 | 6 |
| strong_competent_baseline | marker | 0.004161893631 | 0.007832289191 | 6 |
| strong_competent_baseline | deformation | 0.01216672934 | 0.02035850567 | 0, 6, 9, 11 |
| strong_b | tissue | 0.02797627677 | 0.03985835937 | 0, 2, 4, 5, 6, 8, 9, 11 |
| strong_b | interface | 0.005026234634 | 0.01878343233 | 4, 6 |
| strong_b | linear | 0.002106494248 | 0.003669751432 | 0, 6, 7 |
| strong_b | moment | 0.002550769891 | 0.004412594987 | 0, 6, 7 |
| strong_b | marker | 0.004237897671 | 0.006968293051 | 6 |
| strong_b | deformation | 0.01245684633 | 0.02123648971 | 0, 6, 9, 11 |

## Reproduction

Build with gate.sh from this directory to run the five controls and both development verifications. Run SUITE=unseen ./gate.sh oracle1 oracle2 strong_competent_baseline for the first stress pair. Run SUITE=blind ./gate.sh oracle1 oracle2 for the final independent pair. Run bash round2/check.sh to check metrics and update the report. Remove the dev image after verification. The JSON and timing logs in round2/*-results contain the full records.
