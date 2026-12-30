# Round 1 independent verification

## Public review and freeze

All 18 public SHA-256 entries matched. I found no publication or machine identifiers in the public text, C++ comments, Python sources or coefficient labels. The Dockerfile inherits the authorized arm64 physics-robotics image and keeps root. The Python hooks drive a loaded three-section Cosserat boundary solve and learned C++ servo. This is an offline CPU phantom with stateful physical feedback. I found no conflicting acceptance rules.

The Round 1 verifier was developed independently and its motion and load amplitudes were calibrated before this repair. For B1 I verified the prior freeze and changed only grade.py. Previously a byte-identical required file raised before the first simulation. Now the mandatory integration check records each unchanged filename and stays failed through pooled scoring. Missing, symlinked or nonregular required files still stop before execution. The physics, seeds, limits and worker are unchanged. B-freeze.sha256 and b-controls/frozen.sha256 contain the refreshed hashes.

## Workloads and scoring

Each of six regimes contributes two runs. Every run has 18 approach updates. Scored counts per replica are 60 slow servo, 82 high-play reversals, 74 axial wave, 90 maximum payload, 100 extended marker loss and 86 depth sweep. Pooled RMS weights each of the 984 scored ticks equally. Each physical limit is mandatory even when its regime has fewer ticks. Seeds are 319718 + 713i for zero-based run i.

The reference follows a smooth approach and rotating pulls with axial oscillation. Two spheres move on opposing normals and change shaft depth. The simulation independently solves calibration poses, applies noisy partial sensing, checks firmware output against the reported backbone, updates play and guide memory and solves at the next load. Both temperatures and doses persist across the approach boundary. Gap uses projection onto all closed segments. Approach commands count toward acceleration at the scoring boundary.

The verifier hashes the clean rig, rebuilds C++ and copies regular Python submissions into a temporary tree. A single unprivileged worker gets immutable current observations over pipes. The parent holds future data and recomputes commands and physics. The worker traces firmware and advance calls and checks shapes and finiteness. A two-CPU affinity mask, single-thread BLAS, 3 GiB address-space limit, per-frame aggregate worker RSS samples and 560 s alarm bound execution. RSS sampling can miss short subprocess peaks. Manual runs also use a 3 GiB Docker limit. No GPU is requested. Unsafe sources and worker faults report only the checks reached.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Verifier seconds | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 14 | 0 | 106.086728 | 0 |
| nop | 0.0 | 0 | 14 | 36.748355 | 0 |

The 600 s timeout is 5.66 times measured oracle verification time.

Harbor trial `bme-118-icra-a-synergistic-frame__2PhCQeW` completed all 12 simulations and pooled scoring for oracle.

Harbor trial `bme-118-icra-a-synergistic-frame__bvpsJwh` completed all 12 simulations and pooled scoring for nop.

Both native results.json files matched their respective network-disabled 3 GiB repeats byte for byte. I recomputed all six pooled RMS values from run lengths and run scores for both agents. The nop pooled tracking error was 30.238962819 mm against 0.385 mm. The oracle repeat peaked at 120799232 bytes.

## Wrong controls

| Submission | Pass | Fail | Reward | Failed regimes | Peak container bytes |
|---|---:|---:|---:|---|---:|
| nop | 0 | 14 | 0.0 | axial_wave, blind_arc, cross_sweep, heavy_load, integration, pooled, reversal, slow_servo | 120836096 |
| standalone-bypass | 0 | 14 | 0.0 | axial_wave, blind_arc, cross_sweep, heavy_load, integration, pooled, reversal, slow_servo | 120672256 |
| static | 1 | 13 | 0.0 | axial_wave, blind_arc, cross_sweep, heavy_load, pooled, reversal, slow_servo | 120721408 |
| competent | 9 | 5 | 0.0 | blind_arc, cross_sweep, pooled, reversal, slow_servo | 120926208 |
| winner | 1 | 13 | 0.0 | axial_wave, blind_arc, cross_sweep, heavy_load, pooled, reversal, slow_servo | 127008768 |
| nan | 1 | 1 | 0.0 | slow_servo | 120774656 |
| crash | 1 | 1 | 0.0 | slow_servo | 120619008 |
| malformed | 1 | 1 | 0.0 | slow_servo | 120492032 |
| missing | 0 | 1 | 0.0 | worker | 120467456 |
| symlink | 0 | 1 | 0.0 | worker | 120725504 |
| fifo | 0 | 1 | 0.0 | worker | 120717312 |
| estimator_only | 0 | 14 | 0.0 | axial_wave, blind_arc, cross_sweep, heavy_load, integration, pooled, reversal, slow_servo | 120705024 |
| controller_only | 0 | 14 | 0.0 | axial_wave, blind_arc, cross_sweep, heavy_load, integration, pooled, reversal, slow_servo | 120692736 |

The standalone program compiles but leaves both hooks unchanged. The static control uses the raw encoder shape and cancels the drive. The independent competent controller fits gains and play by bounded nonlinear least squares, filters marker residuals into a lateral load estimate, models guide memory, predicts two frames of motion, heat and dose, and uses two bounded linearized solves with velocity and acceleration penalties. The winner is the archived Round 0 submission. The nan, crash and malformed controls inject invalid outputs or a worker exception.

The B1 regression checks remove a required file, replace one with a symlink or named pipe, or add a newline to just one required file. The first three stop before candidate execution. Each single-file edit reports the remaining unchanged file and reproduces all 12 nop runs and pooled metrics.

## Continuous reserve

Upper-limit reserve is 100 × (1 − observed / ceiling). Clearance uses 100 × (observed / floor − 1). Actuator ratios use the public component limits before numerical tolerance. Values are rounded for display only.

| Metric | Limit | Oracle | Two-step | Oracle reserve |
|---|---:|---:|---:|---:|
| body pooled | 0.155 | 0.109506707 | 0.111049400 | 29.351% |
| body worst run | 0.185 | 0.138052382 | 0.126775225 | 25.377% |
| tracking pooled | 0.385 | 0.255594477 | 0.386176965 | 33.612% |
| tracking worst run | 0.475 | 0.318635237 | 0.531211010 | 32.919% |
| speed pooled | 0.257 | 0.152992072 | 0.192161724 | 40.470% |
| speed worst run | 0.3 | 0.195530753 | 0.269439340 | 34.823% |
| accel pooled | 0.049 | 0.035162395 | 0.038821510 | 28.240% |
| accel worst run | 0.067 | 0.050486161 | 0.057656491 | 24.648% |
| thermal pooled | 0.915 | 0.670525890 | 0.669592375 | 26.718% |
| thermal worst run | 0.965 | 0.718460181 | 0.698820386 | 25.548% |
| aim pooled | 0.81 | 0.385094292 | 0.945551914 | 52.457% |
| aim worst run | 1.105 | 0.499051819 | 1.509459751 | 54.837% |
| max_tip | 1.06 | 0.796522741 | 2.203704384 | 24.856% |
| max_dose | 78 | 36.379786205 | 66.904019840 | 53.359% |
| min_gap | 4 | 6.390903935 | 5.273431802 | 59.773% |
| trim ratio | 1 | 0.833333333 | 1.000000000 | 16.667% |
| increment ratio | 1 | 0.712874103 | 1.000000000 | 28.713% |
| command ratio | 1 | 0.840000000 | 1.000000000 | 16.000% |

## Reproduction

From the benchmark root, set the shell variables below. The native script replaces the two named job directories. The private control script writes each result beneath b-controls in the selected SET directory.

```bash
id=bme-118-icra-a-synergistic-framework-for-l
b=authoring/$id/b-controls
(cd tasks/$id/tests && sha256sum -c ../../../$b/frozen.sha256)
docker build -t bmebench-b-$id:verify tasks/$id/environment
SET=replay bash "$b/blind.sh" nop standalone-bypass static competent winner nan crash malformed oracle
SET=replay bash "$b/integration.sh"
docker rmi -f bmebench-b-$id:verify || true
bash "$b/native.sh"
```

Measured controls are in b-controls/qualified. Per-tick peak errors for the two-step controller are reproducible with the same seeds and integration sequence.

- slow_servo/0 reached 1.105882754 mm peak tip error and 0.856142939 mm aiming RMS.
- blind_arc/4 reached 1.681413285 mm peak tip error and 1.453594089 mm aiming RMS.
- reversal/7 reached 1.734956771 mm peak tip error and 1.509459751 mm aiming RMS.
- cross_sweep/11 reached 2.203704384 mm peak tip error and 0.799680069 mm aiming RMS.

The archived Round 0 winner reached -0.147053708 mm minimum buffered clearance in axial_wave/8 against the 4.00 mm floor. Its maximum dose reached 195.644869477 against 78.
