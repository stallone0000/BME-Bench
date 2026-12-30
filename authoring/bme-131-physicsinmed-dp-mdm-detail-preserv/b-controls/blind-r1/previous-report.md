# Role B independent verification · Round 1

**Needs Role A repair.** The native oracle fails all five limits on train 03 and consequently all five pooled limits. It passes the other 23 trains, replay and integrity. The strong independent solver meets every limit on this counterexample. Across the full suite it fails unseen-spectrum error on nine trains distributed evenly across periodic, late and burst acquisition.

## Reproducible phase ambiguity

Run `bash "$b/diagnose.sh"` after the manual build below. The private script calls `make(3)` with seed 392914 and reconstructs the same scan under five initial phase choices. The unmodified branch duplicates the native errors. The 38 × 34 grid has eight coils and four shots including the reference. The smooth sinusoidal field has amplitude 145 Hz. The maximum absolute drift components are 1.42504742 radians, 1.76644929 rows and 1.64162291 columns. The maximum signal amplitude is 0.93. There are 987, 991, 987 and 992 acquired bins and 162 corrupt entries among 29,064 peripheral coil entries. The maximum coil power normalization error is 2.39 × 10⁻⁷ or less.

| Train 03 | Detail | Unseen | Decay | Calibration | Inlier |
|---|---:|---:|---:|---:|---:|
| Oracle | 5.8476588355 | 4.8688987898 | 1.1232599506 | 1.6799656447 | 1.4868803324 |
| Strong | 0.0077509456 | 0.0095420434 | 0.0030140425 | 0.0031616250 | 0.0077850948 |
| Diagnostic +2π | 0.0059912518 | 0.0056340270 | 0.0030604642 | 0.0019764196 | 0.0080561775 |
| Ceiling | 0.01945 | 0.01565 | 0.00748 | 0.00609 | 0.01535 |

The oracle initializes the two endpoint phase maps independently in `Chemical.initial`. Endpoint complex data cannot distinguish integer turns. Interpolating the phase to the two middle echoes makes those choices observable. Shifting only the last endpoint by +2π immediately after initialization removes the failure on this scan. The other tested shifts fail. Role A should resolve the relative turn using middle-echo agreement under the water/fat model and the field bounds, then rerun the full suite. A constant shift is only a diagnostic for this counterexample. No reference change was made. Full precision is recorded in `b-controls/blind1/diagnosis.txt`.

## Independent design

The 11 public SHA-256 digests matched the handoff. The visible text contained anonymous licensing and Apache attribution, with no paper identifiers or private machine paths. The Dockerfile uses the authorized imaging base and inherits root. The task specifies zero GPUs and CPU NumPy/SciPy. It exercises the supplied complex coil Fourier kernels, patch lift, rank-18 projection, overlap fold and predictor-corrector reconstruction. The fixed engine and acquisition equations determine the scoring order. No additional medical safety or GPU requirement was imposed.

I wrote the scanner generator, independent double-precision metric implementation, grader and worker before opening the solution. The first transport stalled when a timed subprocess communication left the scan partly written. I replaced that input pipe with an anonymous temporary file. I discarded the interrupted trial and its cleanup error. The workloads, scoring rules and controls use the same generator throughout. The final hashes are in `b-controls/blind1/frozen`.

Train i uses NumPy default_rng with seed 392911 + i. The quotient of i by six selects diagonal staggering, periodic lines, declining late variable density or random coverage with three-bin coil bursts. The remainder selects thin septa, exact opposed-phase cancellation, a 120/s decay lesion, wrapped off-resonance, fat-rich islands or endpoint reversal at the displacement and phase limits. All trains contain partial volumes, nonuniform coil sensitivities, affine drift, independent noisy navigation and unlabelled peripheral interference. The 32–42 pixel dimensions include rectangular arrays. Each family spans four protocols. These are synthetic signal tests only.

The grader stages only the four contract files after checking size, type, digests and protected prefixes. It runs unprivileged fresh interpreters with one BLAS thread, an unwritable current directory and separate binary result channel. The parent retains truth and corruption masks, monitors cgroup working set and worker RSS, and independently re-encodes the returned complex64 stack. The scanner must call each of the three repeated operations 600 times and project four references. Each train passes only if all five limits hold. Each contributes 1/24 to every pooled metric. Integrity, 24 trains, byte replay of train 00 and pooled limits give 27 mandatory verdicts. Family counts overlap. Unexecuted checks count as blocked failures. The instrumentation checks ordinary integration errors and direct bypasses. It cannot certify arbitrary hostile Python running inside the interpreter.

The standalone control replaces the scanner with direct coil combination. The naive control corrects constant phase and smooths each echo. The strong control estimates an affine trajectory by weighted complex navigator fitting, then uses inverse-variance robust iteratively reweighted conjugate-gradient SENSE, background suppression, local decay shrinkage and residual-dependent receiver gains. The archived control installs the recovered Round 0 winner from `a-controls/r0_winner` verbatim.

## Native Harbor 0.28.0

| Agent | Trial | Reward | Verification seconds | Exceptions | Peak worker MiB | Peak working set MiB |
|---|---|---:|---:|---:|---:|---:|
| oracle | 3JgBAXt | 0.0 | 113.511427 | 0 | 69.17 | 81.36 |
| nop | JW78YXT | 0.0 | 68.248737 | 0 | 38.54 | 59.27 |

The 600 s timeout gives 5.286× the measured oracle time. The required minimum is 454.045708 s.

## Discrimination and fault probes

| Implementation | Passed | Failed or blocked | Reward | Failed trains by protocol in contract order |
|---|---:|---:|---:|---|
| oracle | 25 | 2 | 0.0 | 1, 0, 0, 0 |
| nop | 2 | 25 | 0.0 | 6, 6, 6, 6 |
| standalone | 0 | 27 | 0.0 | blocked |
| naive | 2 | 25 | 0.0 | 6, 6, 6, 6 |
| strong | 18 | 9 | 0.0 | 0, 3, 3, 3 |
| archived | 16 | 11 | 0.0 | 1, 4, 2, 3 |
| malformed | 1 | 26 | 0.0 | blocked |
| nan | 1 | 26 | 0.0 | blocked |
| crash | 1 | 26 | 0.0 | blocked |

## Error measurements

Each maximum is taken separately across six trains. Parentheses give the zero-based worst train. Margin is 100 × (ceiling − oracle) / ceiling. The JSON records retain full precision.

| Scope | Metric | Oracle | Strong | Round 0 | Ceiling | Margin |
|---|---|---:|---:|---:|---:|---:|
| mean | detail | 0.2499827762 | 0.0095280621 | 0.0101761539 | 0.01970 | -1168.948% |
| mean | unseen | 0.2095338235 | 0.0153928826 | 0.0166819303 | 0.01660 | -1162.252% |
| mean | decay | 0.0503991374 | 0.0045939161 | 0.0040705813 | 0.00785 | -542.027% |
| mean | calibration | 0.0722884332 | 0.0042895308 | 0.0046777670 | 0.00588 | -1129.395% |
| mean | inlier | 0.0704751048 | 0.0084872331 | 0.0089287568 | 0.01710 | -312.135% |
| staggered | detail | 5.8476588355 (03) | 0.0086260952 (02) | 0.0129179391 (03) | 0.01945 | -29965.084% |
| staggered | unseen | 4.8688987898 (03) | 0.0111444355 (01) | 0.0158730992 (03) | 0.01565 | -31011.174% |
| staggered | decay | 1.1232599506 (03) | 0.0042421726 (02) | 0.0041458123 (02) | 0.00748 | -14916.844% |
| staggered | calibration | 1.6799656447 (03) | 0.0036795127 (00) | 0.0050234107 (03) | 0.00609 | -27485.643% |
| staggered | inlier | 1.4868803324 (03) | 0.0079266005 (01) | 0.0085501155 (03) | 0.01535 | -9586.517% |
| periodic | detail | 0.0070222015 (08) | 0.0112021005 (08) | 0.0142187187 (06) | 0.02065 | 65.994% |
| periodic | unseen | 0.0074331120 (07) | 0.0175473875 (07) | 0.0266392741 (06) | 0.01632 | 54.454% |
| periodic | decay | 0.0042758305 (07) | 0.0049907496 (07) | 0.0042171955 (08) | 0.00886 | 51.740% |
| periodic | calibration | 0.0026288570 (07) | 0.0047690167 (07) | 0.0066565183 (06) | 0.00605 | 56.548% |
| periodic | inlier | 0.0101116848 (07) | 0.0097232491 (07) | 0.0100873428 (07) | 0.01775 | 43.033% |
| late | detail | 0.0070495066 (17) | 0.0101238041 (13) | 0.0110961844 (12) | 0.01905 | 62.995% |
| late | unseen | 0.0100269575 (17) | 0.0264852592 (13) | 0.0258183707 (12) | 0.02090 | 52.024% |
| late | decay | 0.0041110791 (14) | 0.0075830456 (14) | 0.0083445775 (15) | 0.00891 | 53.860% |
| late | calibration | 0.0025557176 (17) | 0.0049965675 (13) | 0.0058883245 (12) | 0.00584 | 56.238% |
| late | inlier | 0.0081210117 (15) | 0.0078311503 (15) | 0.0082823999 (15) | 0.01390 | 41.575% |
| bursts | detail | 0.0088652462 (18) | 0.0110958261 (18) | 0.0131168988 (21) | 0.02280 | 61.117% |
| bursts | unseen | 0.0100894040 (18) | 0.0188254136 (18) | 0.0253589622 (21) | 0.01760 | 42.674% |
| bursts | decay | 0.0051371254 (18) | 0.0063065170 (20) | 0.0054437887 (20) | 0.00893 | 42.473% |
| bursts | calibration | 0.0033330158 (18) | 0.0050793472 (18) | 0.0075596426 (21) | 0.00680 | 50.985% |
| bursts | inlier | 0.0115886592 (21) | 0.0112207774 (21) | 0.0123562900 (21) | 0.02238 | 48.219% |

## Reproduction

Run from the benchmark root. The native script replaces the two named Harbor job directories. Use the JSON files in `b-controls/blind1` for per-train metrics. The full native trial data live in `synth/b-verify-jobs` under the task ID with the corresponding agent suffix.

```bash
id=bme-131-physicsinmed-dp-mdm-detail-preserv
b=authoring/$id/b-controls/blind1
sha256sum -c "$b/frozen"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for control in standalone naive strong archived crash nan malformed
do
    bash "$b/run.sh" "$control"
done
docker rmi -f bmebench-b-$id:verify || true
bash "$b/native.sh" oracle nop
python3 "$b/summary.py"
python3 "$b/table.py"
```
