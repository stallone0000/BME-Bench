# Independent commissioning verification

## Scope and independence

All 18 public hashes matched PUBLIC-HANDOFF.md. I checked the public text, C++ comments and coefficient labels for attribution and local identifiers. I found no leaks. The authorized arm64 physics-robotics base has the default root user. The task uses loaded rod integration and learned firmware with stateful transmission dynamics. The public contract specifies the update order, sampling, tolerances and pooling. I found no scoring ambiguity.

I set aside the prior tests unread and wrote the worker, simulator, generator and score calculation before opening the solution. The initial hashes are in b-controls/frozen.sha256. That workload exceeded the peak limit on reversal run 6 (1.24363 mm against 1.10) and left only 5.8% pooled exposure margin. After the blind design I calibrated the motion, force and sphere profiles against measured margins. A higher-frequency force trial also exceeded the estimation budget. The final profiles slow the reversal and depth sweep, increase axial motion, and vary radial separation and bearing faster than the initial profiles. I added logging of peak actuator fractions. No scoring rule or acceptance threshold changed. B-freeze.sha256 records the final files used for all results below.

## Test design

The private process advances the authoritative full-resolution cold-start C++ rod. It computes the nominal prior, recomputes the embedded drive, checks the 1e-10 mm drive tolerance and applies trim, command, response lag, play and gain in order. Both spheres are checked against all 30 closed segments after every update. First scored acceleration uses the last approach increment. Trial RMS values use scored ticks only. The pooled case concatenates all 999 scored ticks. There are 216 additional approach updates.

Each family has two orientations with distinct fixed noise, calibration and transmission draws. Run indices start at zero.

|Runs|Regime|Challenge|
|---|---|---|
|0, 6|Reversal|Cable play and gain at opposite endpoints|
|1, 7|Lag|Interleaved response fractions 0.4 and 0.8|
|2, 8|Occlusion|Seven-tick marker gaps with overlap|
|3, 9|Load step|Discontinuous transverse loads over continuous drift|
|4, 10|Sweep|Both closest shaft locations move over ten intervals each|
|5, 11|Payload|Maximum 0.21 N axial weight|

A single unprivileged worker receives the declared frames through a binary pipe. Inputs use read-only buffers. The parent loads hash-checked files and copies only eligible Python sources into a temporary runtime. The worker checks the firmware call, advance arguments, output shape, numeric type and finiteness. No candidate result file is read. The worker has two-CPU affinity, single-thread BLAS and a 3 GiB address-space ceiling. Docker controls also have a 3 GiB container limit. Harbor uses the supplied 4 GiB container setting. The worker limit applies per process. Python instrumentation checks ordinary integration errors and is not a sandbox against malicious native code.

## Discrimination

|Submission|Pass|Fail|Total|Reward|Failed checks|
|---|---:|---:|---:|---:|---|
|Harbor oracle|13|0|13|1.0|None|
|Harbor nop|0|1|1|0.0|AssertionError('unchanged cosserat.py')|
|nop|0|1|1|0.0|AssertionError('unchanged cosserat.py')|
|standalone-bypass|0|1|1|0.0|AssertionError('unchanged cosserat.py')|
|static|0|13|13|0.0|backbone, exposure, gap, peak, tracking|
|strong|0|13|13|0.0|acceleration, exposure, gap|
|tuned|10|3|13|0.0|acceleration, exposure, gap, peak, speed, tracking|
|crash|0|1|1|0.0|ValueError('worker stopped or invalid response')|
|nan|0|1|1|0.0|ValueError('worker stopped or invalid response')|
|malformed|0|1|1|0.0|ValueError('worker stopped or invalid response')|

A failed integration prerequisite ends grading with one recorded failure. Completed workloads have 12 mandatory run cases plus one pooled case. Each run requires every applicable check. Pooling weights runs by scored duration.

The archived winner uses joint bounded calibration, a marker-weighted force estimate with exponential smoothing, play propagation, loaded finite differences and two bounded least-squares updates over a two-step horizon. It failed runs 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11. The separate tuned control uses the full trim allowance, a 6.7 mm clearance target and a higher acceleration penalty. It failed runs 1, 6. The static control cancels the drive and estimates from encoders. The standalone program compiles but leaves the hooks untouched.

## Native Harbor 0.28.0

The oracle earned 1.0 in 70.201636 s of verification. Nop earned 0.0 in 0.435462 s. Both jobs completed with zero exceptions. The 600 s timeout gives 8.55 times the oracle duration. The internal guard is 560 s. Times use the trial verifier timestamps. The job directories under synth/b-verify-jobs end in -oracle and -nop.

Margins divide distance to the limit by that limit. Gap is a floor. Trim, rate and command are maximum componentwise fractions over all updates. Millimetres apply to physical errors, exposure and gap.

|Axis|Limit|Oracle|Margin|Archived|Tuned|
|---|---:|---:|---:|---:|---:|
|Pooled backbone|0.155|0.118777175|23.37%|0.109641449|0.110108196|
|Pooled tracking|0.372|0.255650348|31.28%|0.217401521|0.332139768|
|Pooled speed|0.195|0.128557121|34.07%|0.131172500|0.157951306|
|Pooled acceleration|0.0282|0.015685891|44.38%|0.023577545|0.032448041|
|Pooled exposure|0.119|0.082564018|30.62%|0.446073422|0.141728750|
|Worst run backbone|0.207|0.130422819|36.99%|0.121695765|0.124170935|
|Worst run tracking|0.565|0.292258278|48.27%|0.250941612|0.779594369|
|Worst run speed|0.232|0.140588937|39.40%|0.147438097|0.267315949|
|Worst run acceleration|0.0325|0.017837113|45.12%|0.041244733|0.065654075|
|Worst run exposure|0.167|0.138331339|17.17%|0.543969675|0.435775634|
|Minimum gap|5.1|6.353302544|24.57%|5.093585602|4.986898216|
|Maximum tip error|1.1|0.914430702|16.87%|1.091313590|3.054787683|
|Maximum trim fraction|1|0.674998375|32.50%|0.824676814|1.000000000|
|Maximum rate fraction|1|0.359345251|64.07%|0.930350236|1.000000000|
|Maximum command fraction|1|0.501533831|49.85%|0.463311535|1.000000000|

A second offline Docker oracle run under a 3 GiB cgroup limit produced byte-identical results.json and a recorded cgroup peak of 78,270,464 bytes.

Full precision results are in the Harbor verifier logs and b-controls/final. Reproduce with b-controls/native.sh from the benchmark root and SET=final bash b-controls/exercise.sh nop standalone-bypass static strong tuned crash nan malformed from the authoring directory after building the public image as b118-local.
