# Independent grading decision

**needs_a_repair**. The full Cauchy control earned 1.0 on 91/91 mandatory checks. The Huber control earned 0.0 on 90/91 and missed only one family. The archived winner failed two. The native oracle and nop rewards, verifier time, resource use and minimum oracle margins all meet their gates.

## Counterexample and repair

Run the supplied private Cauchy control on all twelve fixed records. It uses the coupled forward solver, searches the five possible clock offsets separately per tool, and fits all ten parameters by damped, bounded Gauss–Newton. It projects out tool drift and per-frame registration by weighted least squares, with a common weight for each observed vector. The only change from the independent Huber control is the standard Cauchy weight 1 / (1 + mean squared standardized vector residual / scale²). Both use the same ten-iteration budget, numerical sensitivities and scale schedule. No control uses test data outside the driver input.

For example, specimen 2 has tissue RMS 0.004636532272454122 for the oracle, 0.004955838126516611 for Cauchy and 0.025969734439686865 for Huber against 0.0256. Huber still passes the deformation gate on specimen 11 at 0.01371565499332423 against 0.01375. The archived winner misses both gates.

**Ceiling changes alone cannot separate Cauchy on this suite.** Over the 72 individual scores and six pooled scores the largest Cauchy / oracle ratio is 1.1291272250650533 (linear impulse, specimen 3). A ceiling retaining 15% oracle margin must be at least 1 / 0.85 ≈ 1.17647 times the oracle value. Every such ceiling also admits Cauchy. Preserve these records as a regression check. For the next round, qualify less informative acquisitions with competing rotational and translational transfer loads, then test the two block-weighted controls on a separately frozen panel. If discrimination still fails, revise the acquisition model and public contract together. Recheck the full margin and discrimination matrix before release.

## Independence and physical coverage

All 22 public files matched the handoff. A public source and path scan found no provenance or host leaks. The physics-robotics ARM64 base ran as root. No blocking contract ambiguity was found. The task runs the 16³ MLS-MPM host, quadratic transfers, finite deformation update and arc and strand queries on CPU. Only the three allowed extensions are collected. The original tests are preserved in `b-original-tests`. The new fixtures, observer and scorer were frozen in `b-controls/blind3/frozen.sha256` before solution access. The earlier reference headers received temporary appended definitions during setup. Those additions were removed before controls ran.

The private generator uses seeds 571389 through 571400 and the public engine. An independent solver eliminates the common nodal velocity, assembles the twelve rigid velocity unknowns in double precision and solves the symmetric system by LDLT. It advances one fading stress history per particle. Calibration has 512 particles, four regions, six markers per region, and all twelve duration × instrument settings. The audit checks sampling, vector gaps, clock edges, speed and inertia bounds and output dimensions. The generator applies delayed, load-biased gain loss and pickup, affine drift, marker dropout, tracking contamination and correlated registration. Each replay rotates the thread direction, changes both twists and reduces the drive amplitudes. Six equally weighted pairs span the following regimes.

| IDs | Replay frames | Needle mass (mg) | Relaxation time (ms) |
| --- | --- | --- | --- |
| 0–1 | 36, 40 | 8, 11 | 0.240, 0.294 |
| 2–3 | 44, 48 | 14, 17 | 0.348, 0.402 |
| 4–5 | 52, 56 | 20, 23 | 0.456, 0.510 |
| 6–7 | 60, 64 | 26, 29 | 0.564, 0.240 |
| 8–9 | 68, 72 | 32, 35 | 0.294, 0.348 |
| 10–11 | 76, 80 | 38, 41 | 0.402, 0.456 |

The observer reconstructs net linear and angular responses on every host simulation, including fits, then tests the final relative velocity law at every active pair. The fixed engine checks inactive impulses, grid containment and volume ratios. The verifier checks determinant bounds and the full midpoint field, then scores clean transfers and parameter recovery. One host gate, twelve midpoint gates and six families of thirteen numerical gates all carry veto power. A build rejection ends evaluation at the host gate.

Each invocation starts a freshly built static executable in an unprivileged chroot with a 768 MiB address limit, 2 MiB stream caps and a 30 second deadline. The build has 160 seconds. The verifier initializes failure logs and cleans its scratch directory on exit. Private negative probes rejected nonfinite output, abort, allocation above the memory budget, stream overflow and malformed shape. The driver has no public malformed-input recovery requirement. No extra invalid clinical inputs count toward reward. The bypass builds and runs a substitute driver, then fails the fixed driver digest. Static uses correct physics and midpoint identification. No timing score or GPU requirement applies.

## Native Harbor 0.28.0

| Agent | Pass | Fail | Reward | Exceptions | Verifier seconds | Timeout multiple |
| --- | --- | --- | --- | --- | --- | --- |
| oracle | 91 | 0 | 1.0 | 0 | 59.059897 | 10.16 |
| nop | 1 | 90 | 0.0 | 0 | 7.56106 | 79.35 |

## Manual controls on the frozen suite

| Control | Pass | Fail | Reward | Peak bytes | Failed families |
| --- | --- | --- | --- | --- | --- |
| nop | 1 | 90 | 0.0 | 121057280 | deformation (13), impulse (13), interface (13), markers (13), midpoint (12), moment (13), tissue (13) |
| bypass | 0 | 1 | 0.0 | 51621888 | host (1) |
| static | 13 | 78 | 0.0 | 518778880 | deformation (13), impulse (13), interface (13), markers (13), moment (13), tissue (13) |
| archived | 89 | 2 | 0.0 | 603922432 | deformation (1), tissue (1) |
| strong | 90 | 1 | 0.0 | 526315520 | tissue (1) |
| cauchy | 91 | 0 | 1.0 | 527011840 | none |

## Numerical comparison

| Gate | Axis | Ceiling | Oracle | Oracle margin | Strong Huber | Cauchy | Archived |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | tissue | 0.01405 | 0.0030162710268445392 | 78.5319% | 0.008963799622300908 | 0.0030787055759185756 | 0.01008317226683518 |
| pooled | interface | 0.00205 | 0.0007220248170392965 | 64.7793% | 0.0016559536300258567 | 0.0007321115022968721 | 0.001718299034013571 |
| pooled | impulse | 0.000955 | 0.00010034566785005067 | 89.4926% | 0.0004238976654789889 | 0.00010141764986225095 | 0.0004327983076943895 |
| pooled | moment | 0.00121 | 0.00010278332353633403 | 91.5055% | 0.0005196571209188941 | 0.00010447123838625211 | 0.0005575787876020453 |
| pooled | markers | 0.00271 | 0.0004818618273452636 | 82.2191% | 0.0012860368267984883 | 0.0004862277823379408 | 0.0013592759409292927 |
| pooled | deformation | 0.0072 | 0.0015800475451710906 | 78.0549% | 0.004804999149938253 | 0.0016042565338214383 | 0.00514118644581 |
| worst | tissue | 0.0256 | 0.00626625147395066 (#11) | 75.5225% | 0.025969734439686865 (#2) | 0.006406529269609712 (#11) | 0.028760434558388566 (#2) |
| worst | interface | 0.00575 | 0.0017745604141305982 (#7) | 69.1381% | 0.0034272630736494943 (#3) | 0.0017988400837236661 (#7) | 0.0032536225722082767 (#3) |
| worst | impulse | 0.0027 | 0.00021548867737423416 (#7) | 92.0189% | 0.0007622883817400657 (#11) | 0.00021808998521180093 (#7) | 0.0007755790183421876 (#11) |
| worst | moment | 0.00378 | 0.0001877225792955637 (#7) | 95.0338% | 0.0007852847654781327 (#3) | 0.00018956970861471275 (#7) | 0.0009048717668369541 (#3) |
| worst | markers | 0.00685 | 0.0010770844529143773 (#3) | 84.2761% | 0.002345676316428066 (#11) | 0.0010777542412399867 (#3) | 0.0023027429135857084 (#11) |
| worst | deformation | 0.01375 | 0.0040603927083004065 (#3) | 70.4699% | 0.01371565499332423 (#11) | 0.004182681840648984 (#3) | 0.01408668145830957 (#11) |

Specimen IDs are zero-based. Margin is 100 × (1 − error / ceiling). Pooled errors weight each specimen equally. All 12 midpoint discrepancy ratios are zero.
An instrumented rerun with a 3 GiB cgroup reproduced every result, peaked at 533082112 bytes and measured maximum contact residual 1.621184728244533e-06 mm/ms against 0.0002 across 36 processes.

## Earlier suite cross-check

The preserved earlier suite also misses the two-family discrimination requirement for the Cauchy control. In separate offline Docker runs, Huber earned 0.0 with 74/103 passing, while Cauchy earned 0.0 with 102/103 passing. Its only miss was specimen 6 tissue RMS 0.028139942231710097 against 0.0256. It passed every pooled check. Restoring the previous fixtures alone would therefore leave the release gate unresolved. These supplemental runs are separate from both native Harbor trials.

## Reproduction

Run from the repository root. The private generator source is in `$b/generate.py`. To regenerate without overwriting the frozen inputs, run it in the base image with the private reference directory mounted under /gen and an empty directory mounted at /out. The saved reference binary can be rebuilt with the supplied build.sh in /gen/ref. The two native jobs are under synth/b-verify-jobs with the task ID and agent suffix. Prior job directories were moved aside because automatic approval rejected recursive forced deletion.

```bash
id=bme-124-iros-cressim-mpm-a-material-point
t=tasks/$id
b=authoring/$id/b-controls/blind3
(cd "$t/tests" && sha256sum -c "../../../$b/frozen.sha256")
python3 "$b/audit.py" "$t/tests"
docker build -t "bmebench-b-$id:verify" "$t/environment"
for c in nop bypass static archived strong; do bash "$b/control.sh" "$c"; done
bash "$b/cauchy.sh" cauchy
bash "$b/negative.sh"
bash "$b/measure.sh"
bash "$b/original.sh" strong
bash "$b/original-cauchy.sh" cauchy
docker rmi -f "bmebench-b-$id:verify" || true
python3 "$b/report.py"
```
