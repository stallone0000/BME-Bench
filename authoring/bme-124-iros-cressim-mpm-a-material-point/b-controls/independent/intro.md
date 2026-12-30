# Independent verification of embedded suture calibration

## Scope and independence

I verified all 22 public file hashes against the handoff, reviewed the public strings for identity and provenance leaks, and checked the ARM64 physics-robotics base and default root user. No public leaks or blocking ambiguities were found. This CPU task uses quadratic MLS-MPM scatter and gather, finite-strain updates, per-particle memory, arc and strand projections and finite-inertia rigid dynamics. The host owns the measurements.

The original test directory is preserved privately under `b-controls/independent/original`. I retained the fixed noisy calibration records, specimen parameters and base replay poses from the supplied data. These acquisitions are shared with the development set. I independently changed the replay drives and recomputed all reference fields using a separate C++ forward solver. No stored nominal or target arrays were used. The hidden data and verifier were written and hashed before solution access. A first launch failed because the process count limit applied to the shared unprivileged UID during exec. I moved that limit after the UID change, refroze the grader and reran every control. Only grade.py changed between manifests. All reported Harbor results use the corrected version.

## Workloads and scoring

The twelve records cross all three durations with four instrument noise levels. Each has 24 distinct markers, six per region. The private audit checks the channel scales, missing marker cycle, vector missingness, geometry sizes, masses, inertias and speed limits. The deterministic generator adds six physical regimes with equal specimen weights.

| Specimens | Replay drive |
|---|---|
| 0, 6 | Opposing sinusoidal modulation on the two bodies |
| 1, 7 | Periodic three-frame unloading pulses |
| 2, 8 | Angular excitation increased as translation decreases |
| 3, 9 | Mid-maneuver unloading of the thread |
| 4, 10 | Increasing-frequency modulation staggered by twist component |
| 5, 11 | Repeated four-frame reductions of needle motion |

At each site the independent solver eliminates the common final nodal velocity with a three-dimensional inverse and solves a 12-dimensional rigid inertia system by LDLT. The passive observer instead sums opposite impulses and moments in double precision and evaluates the final relative-velocity law pair by pair, including fitting calls. The fixed host checks inactive impulses, finite state, grid bounds and Jacobians. Every replay checks determinant extrema. All components of the midpoint output include positions and all nine entries of F. Transfer scores use the six published limits, with F measured relative to identity.

The 103 checks comprise one build, twelve midpoint traces, twelve fits with transfer, 72 individual errors and six pooled errors. All are mandatory. A blocked dependent check counts as failed. Pooled values give each specimen weight 1/12. Exact source digests, fresh static linking, an unprivileged chroot containing only the executable, fresh input pipes and capped temporary output files isolate runs. The driver accepts only valid scored programs. Seven private negative probes cover malformed output, size, NaN, bounds and volume violations. Limits are 768 MiB address space per execution, 2 MiB per stream, 30 seconds per execution and 160 seconds per build. Manual runs use a 3 GiB cgroup, no GPU and no network.

## Evidence

The bypass compiles and executes an alternate driver and is rejected by the fixed source digest. The starter violates contact balance. Static uses the independent physical solver with midpoint identification. Symmetric uses bounded central differences, both delay searches, scalar pseudo-Huber reweighting, profiled offsets and drifts and damped Gauss–Newton. Archived replays the prior winning contact and identification sources unchanged. Strong repeats that scalar Huber estimator with the new independent forward solver.
