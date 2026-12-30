# Independent verification of embedded suture calibration

**Ready for C.** All 91 mandatory checks passed for the oracle. All six negative controls earned zero. The smallest oracle margin was 18.489% on marker velocity for specimen 10. The strongest independent joint fit recovered the material and interface parameters but failed both sampled reaction axes in every family.

## Blind review and execution

I read the public package and handoff first. All 22 public hashes matched. The public text and source scan found no identifying paper, account, host, mirror or repository references. The directory identifier remains external. The supplied arm64 physics-robotics image defaults to root. The CPU engine actually scatters stress and affine momentum onto a 16³ grid, queries the arc and polyline, accumulates impulses and moments, then gathers particle velocities and updates F. The driver serializes these operations. I found no contract ambiguity requiring a repair.

I moved the pre-existing tests aside unopened. The independent fixture generator, reference operators, observer, grader and twelve fixtures were frozen before solution inspection. The manifest in b-controls/blind4/frozen.sha256 matched after all trials. No published thresholds were changed. The prior Harbor jobs were moved to private storage because automatic approval review rejected the recursive force-delete. The new job directories contain fresh results.

The offline reference eliminates node velocities and solves the coupled 12-dimensional tool system by double precision LDLT. Each node uses both anisotropic resistances in the same inverse. An independent observer sums opposite linear and angular impulses, reconstructs final relative velocities and checks the contact law on every call, including optimization. It enforces the inactive impulse limit separately. The host checks interior bounds and positive volume during integration. The grader checks the stricter determinant interval on both replays. Regeneration from the independent solver reproduced every midpoint and target output exactly. Target determinant extrema across the panel were 0.976154983 and 1.028177381.

Harbor copies the tests into the main container. The verifier checks fixed digests, file type and size, builds from selected sources in a fresh directory and installs the observer. It runs each fit and replay as an unprivileged process in a fresh process image with a read-only static executable in an otherwise empty chroot. It ignores workspace binaries and output. The runner limits compilation to 160 seconds and 3 GiB address space, and calls to 30 seconds, 768 MiB and 2 MiB per stream. It checks length, finiteness, parameter and phase bounds and exit status. Failure defaults to zero with a JSON record. Malformed outputs are rejected. No malformed calibration inputs are imposed on the fixed driver. The shell removes scratch files on exit. Manual runs used two CPUs, no network and a 3 GiB cgroup. No GPU was requested. The largest recorded manual negative-control peak was under 525 MB. Harbor used the supplied 4096 MB container setting with the process limits above.

## Workloads and weights

Each family contributes two equally weighted specimens. Each specimen has one full midpoint comparison and six individual metrics. Six pooled gates and the fresh build bring the total to 91. All gates are mandatory. No averaging across error types or timing score is used.

| Family | IDs | Layer axis | Relaxation ms | Replay frames | Replay mass per tool mg |
|---|---|---|---:|---:|---:|
| fast-x | 0, 6 | X | 0.24 | 36 | 6 |
| oblique-y | 1, 7 | Y | 0.38 | 44 | 7 |
| crossing-z | 2, 8 | Z | 0.55 | 53 | 8 |
| slow-x | 3, 9 | X | 0.73 | 62 | 9 |
| drift-y | 4, 10 | Y | 0.92 | 71 | 10 |
| long-z | 5, 11 | Z | 1.12 | 80 | 11 |

Seeds 483170 through 483181 select jittered 512-particle beds, specimen parameters, preload signs, marker sets, varying free twists and sensor errors. Preload factors span 0.78 to 0.934 within the allowed interval. The panel covers all three acquisition lengths, four noise settings and five delay choices. Coupled sweeps change orientation, mass, inertia and timestep for replay. The 71 and 80 frame runs exercise clock reuse. Sensor generation includes disjoint tool gaps, complementary phase faults ranked by load, gain and pickup, affine drift, registration innovations, marker loss and background lock. Only sampled reactions use clock mixing. The other fields and midpoint checks use physical output. Results characterize these fixed phantoms.

## Native Harbor and controls

| Run | Pass | Fail | Reward | Verifier seconds |
|---|---:|---:|---:|---:|
| oracle | 91 | 0 | 1.0 | 60.678614 |
| nop | 1 | 90 | 0.0 | 8.879932 |
| bypass | 0 | 1 | 0.0 | 0.003332 |
| static | 13 | 78 | 0.0 | 21.350346 |
| archived | 13 | 78 | 0.0 | 55.748202 |
| cauchy | 27 | 64 | 0.0 | 78.104130 |
| joint-fixed | 65 | 26 | 0.0 | 94.768436 |

Both Harbor 0.28.0 Docker trials completed with zero exceptions. The 600 s allowance is 9.89 times the oracle verifier interval. Native rows use Harbor timestamps. Other rows use grader elapsed time. The bypass stopped at the first digest failure.

## Quantitative comparison

| Axis | Gate | Ceiling | Oracle | Margin | Joint | Cauchy | Exact calibration and clock |
|---|---|---:|---:|---:|---:|---:|---:|
| tissue | mean | 0.0171 | 0.0119139643802 | 30.328% | 0.011935322631 | 0.0262106969624 | 0.011998 |
| tissue | worst | 0.02235 | 0.0133756570443 | 40.154% | 0.0137255311027 | 0.0408663922327 | 0.013076 |
| interface | mean | 0.00425 | 0.00300231079631 | 29.357% | 0.00320024670046 | 0.0146585971353 | 0.0029995 |
| interface | worst | 0.00547 | 0.003276022553 | 40.109% | 0.00476775189572 | 0.0296574169283 | 0.003269 |
| linear | mean | 0.00141 | 0.000499165042723 | 64.598% | 0.133903801815 | 0.209106341541 | 0.000497640321984 |
| linear | worst | 0.00219 | 0.000604227519117 | 72.410% | 0.23980613539 | 0.22211778486 | 0.000604132094377 |
| moment | mean | 0.00181 | 0.000526163265515 | 70.930% | 0.131883161827 | 0.208408954421 | 0.000523485884198 |
| moment | worst | 0.00256 | 0.000726931606761 | 71.604% | 0.243525372489 | 0.234010495058 | 0.000731196934064 |
| marker | mean | 0.00478 | 0.00331725100767 | 30.601% | 0.00337065945642 | 0.0111939159862 | 0.00329068800863 |
| marker | worst | 0.0064 | 0.00521672483415 | 18.489% | 0.00529262814401 | 0.0171675109781 | 0.00493282428883 |
| deformation | mean | 0.0117 | 0.00524790046696 | 55.146% | 0.00525849958247 | 0.0158264266257 | 0.00520920695573 |
| deformation | worst | 0.01725 | 0.00704408469727 | 59.165% | 0.00715363983383 | 0.0251874092106 | 0.00702209816498 |

Worst means the largest individual error per method. The last column isolates preload transfer by replaying the known calibration vector and clock. It is a diagnostic, not a lower bound. The oracle midpoint maximum fraction of tolerance was 0.0

| Family | Oracle failures | Joint failures | Cauchy failures |
|---|---:|---:|---:|
| fast-x | 0 | 4 | 11 |
| oblique-y | 0 | 4 | 10 |
| crossing-z | 0 | 4 | 8 |
| slow-x | 0 | 4 | 12 |
| drift-y | 0 | 4 | 10 |
| long-z | 0 | 4 | 7 |
| pooled | 0 | 2 | 6 |

## Discrimination and reproduction

The bypass compiled and executed its standalone driver before digest rejection. Static uses full coupled physics with midpoint parameters and a fixed clock. Archived uses round3/previous-baseline. Cauchy uses the previous winning blind3/cauchy.cpp unchanged. The independent joint-fixed control in b-controls/blind4/joint.cpp infers signed delays from clock edges and fits ten parameters, all phases, channel drift and registration simultaneously with finite-difference Gauss-Newton and annealed vector Cauchy weights. The reported run uses the corrected sample-to-exposure delay convention. An earlier development run with reversed delay indexing is excluded. The corrected fit failed exactly 24 individual reaction gates and both pooled reaction gates. Its per-exposure robust fit can favor a complementary phase. Specimen 10 illustrates the distinction between recovering raw tissue dynamics and recovering sampled reactions.

From the repository root run the following commands to reproduce the manual controls and diagnostic. The report script also reads the native Harbor job folders under synth/b-verify-jobs. Use the oracle and nop job names ending in -oracle and -nop respectively. Regenerate fixtures with bash /tests/generate.sh in the starter image with a writable copy of tests mounted at /tests. Verification itself uses the frozen JSON and needs no regeneration.

```bash
id=bme-124-iros-cressim-mpm-a-material-point
docker build -t bmebench-b-$id:verify tasks/$id/environment
cd authoring/$id/b-controls/blind4
python3 audit.py
for name in bypass static archived cauchy; do bash run.sh "$name"; done
bash run-fixed.sh joint
bash transfer.sh
python3 report.py
docker rmi -f bmebench-b-$id:verify || true
```
