# Role B independent verification

**Decision — needs_a_repair.** A conventional joint solver passed every mandatory check. The worst oracle inlier error also missed the 15% reserve requirement on two scans. Keep the frozen suite as a regression case. This finding applies to the independent workloads below.

## Public audit and execution

All 11 public hashes matched PUBLIC-HANDOFF.md. The visible files had no identifying paper or machine references. Apache license links and the generic license attribution remain. The ARM64 imaging base has an empty Docker user field and the task inherits root. The public API specifies CPU and the task requests zero GPUs. No accelerator was used. The upstream patch projection, Fourier encoding, reverse updates and receiver data consistency execute in the fixed engine. No contract tie-break or scoring ambiguity was found. No prior round archive was present.

I moved the pre-existing tests aside unread and froze the four new files before inspecting the solution. The manifest is in b-controls/frozen.sha256. The parent computes truth and metrics separately in double precision. It checks fixed hashes, sizes, regular files and editable boundaries and copies only four modules into a read-only directory. Each scan runs in a fresh unprivileged interpreter with one BLAS thread. The worker checks arguments, array results, all 150 predictor/corrector calls per extension, 300 encodes, 151 decodes and one patch projection. The engine checks parameter and gain bounds. The parent compares a fresh scan-05 replay bytewise. Errors and timeouts default to zero. Five additional rejection probes covered an exception, NaNs, excessive gain, stdout and a changed engine. No malformed acquisitions were imposed on candidates.

The 3 GiB check measures worker peak RSS. It does not aggregate concurrent child processes or the separate scoring parent. The worker instrumentation checks the normal execution path and is not a security boundary against arbitrary hostile Python. The shell reserves time for logging and cleanup within the 600 s limit.

## Workloads

The 12 equal-weight scans use seeds 131590 through 131601. Each pair changes shape, coil geometry, shot count or exposure. The object contains partial-volume tissue, narrow curving structures, randomized inclusions and smooth phase. The parent synthesizes unitary centered coil spectra, independent navigator noise, component-wise Gaussian noise and labeled peripheral interference.

| Scans | Regime | Stress |
|---|---|---|
| 00–01 | Reference edge | 16×20 minimum height, four coils and two shots, then sparse spikes |
| 02–03 | Periodic acquisition | Alternating rows or columns with half the peripheral lines missing |
| 04–05 | Oblique motion | Opposing offsets and shifts exactly at the allowed bounds |
| 06–07 | Impulsive interference | 2.1% and 2.5% per-coil peripheral injection probabilities |
| 08–09 | Unequal noise | Coil scales from 0.55 to 1.45 times the nominal component deviation |
| 10–11 | Variable density | Reduced high-frequency coverage, up to 12 coils and nine shots |

## Native Harbor 0.28.0 and manual controls

The native Docker jobs completed with zero exceptions. Oracle verification took 29.260460 s and nop took 16.692337 s. The timeout allows 20.51 times the oracle duration. The 20 checks comprise 12 scan maxima including peak, six means, module integrity and deterministic replay. All are mandatory.

| Run | Reward | Passed | Failed | Failed scans | Failed means | Peak worker KiB |
|---|---:|---:|---:|---:|---:|---:|
| native-oracle | 1.0 | 20 | 0 | 0 | 0 | 87784 |
| native-nop | 0.0 | 2 | 18 | 12 | 6 | 49688 |
| nop | 0.0 | 2 | 18 | 12 | 6 | 49444 |
| standalone | 0.0 | 2 | 18 | 12 | 6 | 49416 |
| static | 0.0 | 4 | 16 | 11 | 5 | 96044 |
| strong | 0.0 | 19 | 1 | 1 | 0 | 99660 |
| adaptive | 1.0 | 20 | 0 | 0 | 0 | 99756 |

The standalone Landweber solver compiled and ran on the public fixture. Its extra file was excluded, and all scored metrics matched nop exactly. Static uses navigator-only least squares, Gaussian smoothing and fixed gain. Strong combines nonlinear navigator fitting, robust joint phase refinement, a complex TV proximal step, phase smoothing and background suppression. It failed only scan-00 inlier at 0.022893 versus 0.0200. Adaptive uses the same solver with a Gaussian width of min(1, 0.032 × shortest dimension), a TV noise multiplier of 1.15 and an imaginary residual fraction of 0.52. It has no case IDs or truth access. This is the winning strong baseline in the comparison below.

## Numerical counterexample

Reserve equals 100 × (ceiling − oracle) / ceiling. Full precision results for each run are preserved under b-controls.

| Axis | Statistic | Oracle | Adaptive strong | Ceiling | Oracle reserve |
|---|---|---:|---:|---:|---:|
| magnitude | mean | 0.003256739557 | 0.005567661635 | 0.0256 | 87.278% |
| magnitude | worst | 0.004994871976 | 0.007824759242 | 0.0382 | 86.924% |
| detail | mean | 0.012298497436 | 0.023192248315 | 0.0724 | 83.013% |
| detail | worst | 0.018235581554 | 0.032291979266 | 0.103 | 82.296% |
| unseen | mean | 0.013114356028 | 0.025693910129 | 0.0858 | 84.715% |
| unseen | worst | 0.016171100403 | 0.044214125642 | 0.137 | 88.196% |
| ramp | mean | 0.002591302565 | 0.002577083974 | 0.0167 | 84.483% |
| ramp | worst | 0.004058980142 | 0.005718203931 | 0.0233 | 82.579% |
| air | mean | 0.000418411199 | 0.000624577746 | 0.00082 | 48.974% |
| air | worst | 0.000748958339 | 0.001080313033 | 0.00133 | 43.687% |
| inlier | mean | 0.009536367006 | 0.010603698225 | 0.0152 | 37.261% |
| inlier | worst | 0.017637484664 | 0.018247035880 | 0.02 | 11.813% |
| peak | worst | 0.877288820679 | 0.876182601033 | 1.14 | 23.045% |

At a 0.0200 inlier ceiling, 15% reserve requires at most 0.017000. Scan-08 (seed 131598) reached 0.017454238647 and scan-09 (seed 131599) reached 0.017637484664. The corresponding adaptive values were 0.018247035880 and 0.018057539177. The oracle passes the contract itself. Its margin fails the authoring gate.

## Repair and replay

Recalibrate the acquisition envelope and published thresholds together. In particular, stress missing high-frequency recovery and phase calibration while keeping receiver noise compatible with the inlier budget. On this suite, mean detail 0.015 and mean unseen 0.016 would separate both methods with over 15% oracle reserve, but those are diagnostics only. Revalidate any revised public limits across independent workloads before adoption. Require the adaptive strategy to fail two axes or two families and rerun native verification. No published limit or frozen scan was changed after observing outcomes.

From the repository root, the following commands reproduce the controls and replace the two named Harbor job directories.

```bash
id=bme-131-physicsinmed-dp-mdm-detail-preserv
b=authoring/$id/b-controls
sha256sum -c "$b/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for mode in nop standalone static strong adaptive; do bash "$b/run.sh" "$mode"; done
bash "$b/rejections.sh"
docker rmi -f bmebench-b-$id:verify || true
bash "$b/native.sh"
```
