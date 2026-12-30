# Release decision

**needs_a_repair**. The reference passes all published checks. The independent counterphase replay for specimen 6 leaves 14.2720% deformation headroom, below the required 15%. The other eleven pooled and worst-case margins meet the release floor. I retained the frozen suite and published ceilings. No post-run selection was performed.

## Independent verification of embedded suture calibration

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

| Run | Passed | Failed | Reward | Verifier seconds | Exceptions |
|---|---:|---:|---:|---:|---:|
| Harbor oracle | 103 | 0 | 1.0 | 68.596831 | 0 |
| Harbor nop | 1 | 102 | 0.0 | 8.890909 | 0 |

| Control | Passed | Failed | Reward | Seconds | Peak MiB | Pooled passes |
|---|---:|---:|---:|---:|---:|---:|
| nop | 1 | 102 | 0.0 | 5.857 | 113.99 | 0 |
| bypass | 0 | 103 | 0.0 | 0.035 | 56.4 | 0 |
| static | 25 | 78 | 0.0 | 20.402 | 507.44 | 0 |
| symmetric | 74 | 29 | 0.0 | 128.27 | 578.2 | 0 |
| archived | 76 | 27 | 0.0 | 78.435 | 574.17 | 0 |
| strong | 76 | 27 | 0.0 | 78.043 | 574.24 | 0 |

| Gate | Axis | Ceiling | Oracle | Margin | Symmetric | Archived | Strong |
|---|---|---:|---:|---:|---:|---:|---:|
| Mean | tissue | 0.01405 | 0.011523826520302594 | 17.9799% | 0.030006739001179367 | 0.027976276765164256 | 0.027976276765164256 |
| Mean | interface | 0.00205 | 0.001685434940331173 | 17.7837% | 0.0052504061877347305 | 0.005026234633882806 | 0.005026234633882806 |
| Mean | linear | 0.000955 | 0.0007758650683541142 | 18.7576% | 0.002203056405788771 | 0.002106494247913254 | 0.002106494247913254 |
| Mean | moment | 0.00121 | 0.0009730609594623029 | 19.5817% | 0.0026494105589365134 | 0.0025507698911344475 | 0.0025507698911344475 |
| Mean | marker | 0.00271 | 0.00221177158600041 | 18.3848% | 0.004427250224554193 | 0.004237897671013558 | 0.004237897671013558 |
| Mean | deformation | 0.0072 | 0.005822300842857358 | 19.1347% | 0.013159779776883982 | 0.012456846331983839 | 0.012456846331983839 |
| Maximum | tissue | 0.0256 | 0.02149259804598418 | 16.0445% | 0.04404579572134632 | 0.03985835936942896 | 0.03985835936942896 |
| Maximum | interface | 0.00575 | 0.004751347157446033 | 17.3679% | 0.01931810153271605 | 0.018783432326162506 | 0.018783432326162506 |
| Maximum | linear | 0.0027 | 0.0022544365862346588 | 16.5023% | 0.003977263217883991 | 0.003669751432381755 | 0.003669751432381755 |
| Maximum | moment | 0.00378 | 0.0030585234493078505 | 19.0867% | 0.004504655032880453 | 0.004412594987184628 | 0.004412594987184628 |
| Maximum | marker | 0.00685 | 0.005789498650293922 | 15.4818% | 0.0071772791555442545 | 0.006968293050617739 | 0.006968293050617739 |
| Maximum | deformation | 0.01375 | 0.011787598258969656 | 14.2720% | 0.02213484435138304 | 0.02123648970756869 | 0.02123648970756869 |

| Axis | Oracle passes | Symmetric passes | Archived passes | Strong passes |
|---|---:|---:|---:|---:|
| tissue | 12 | 3 | 4 | 4 |
| interface | 12 | 10 | 10 | 10 |
| linear | 12 | 9 | 9 | 9 |
| moment | 12 | 9 | 9 | 9 |
| marker | 12 | 11 | 11 | 11 |
| deformation | 12 | 7 | 8 | 8 |

Maximum normalized midpoint discrepancy 0

Recovered replay determinant extrema 0.9059166908 1.09704411

Longest oracle fit plus transfer in seconds 4.354387293104082

Harbor 0.28.0 recorded zero exceptions and a timeout ratio of 8.75×. The manual instrumented oracle repeated reward 1.0 with a peak contact residual of 4.150385074198504e-7 mm/ms against 0.0002, and a cgroup peak of 522870784 bytes. All six manual runs returned zero reward. The symmetric, archived and strong implementations completed all twelve fits and passed all twelve midpoint traces. Each failed every pooled limit.

## Counterexample and repair target

In zero-based fixture 6, the 66-frame transfer scales every free linear and angular component of tool j by 1 + 0.13 sin(21(k+1)/66 + jπ). The oracle fit yields 0.011787598258969656 relative deformation error over 6480 entries. Symmetric yields 0.01713750641115781 and both archived and strong yield 0.016019175610491574. The ceiling is 0.01375. Margin is 100 × (1 − error / ceiling). The 15% release target requires at most 0.0116875, a reduction of 0.000100098258969656. The independent solver reproduced 0.01178765649143889 using the captured oracle parameters. The solver difference is far smaller than the shortfall.

Role A should improve reference estimation on this maneuver and recheck the full table, especially marker transfer on specimen 6 and tissue recovery on specimen 9. If changing the contract instead, the minimum single-deformation ceiling for the measured score is approximately 0.013868, rounded upward to 0.01387. Any such change requires synchronized public and grader limits and renewed validation. No threshold was changed here.

## Reproduction

From the authoring directory, enter `b-controls/independent`. On ARM64 run `python3 reproduce.py` for the counterexample with the stored independent executable and fitted parameters. Run `python3 audit.py`, `python3 negative.py` and `python3 metrics.py` for envelope, parser and score checks. The final manifest is `freeze.sha256`. The initial manifest documents the process-limit fix. The calibration and replay inputs are fixed bytes and generation uses no random draws.

For full reproduction run the following from the benchmark root. The native wrapper replaces the two named verification jobs. Generation writes private copies only.

```bash
i=bme-124-iros-cressim-mpm-a-material-point
b=$PWD/authoring/$i/b-controls/independent
tag=bmebench-b-$i:verify
docker build -t "$tag" "tasks/$i/environment"
docker run --rm --network none --memory 3g -v "$b:/work" -w /work "$tag" sh -ec '(cd ref && ./build.sh) && python3 generate.py'
(cd tasks/$i/tests && sha256sum -c "$b/freeze.sha256")
for c in nop bypass static symmetric archived strong; do bash "$b/control.sh" "$c"; done
bash "$b/instrument.sh"
bash "$b/native.sh" oracle
bash "$b/native.sh" nop
docker rmi -f "$tag" || true
(cd "$b" && python3 metrics.py)
```
