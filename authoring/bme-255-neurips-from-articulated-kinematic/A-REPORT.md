# Round 2 verification

The archived winner reproduced all 58 checks and every original metric on the archived task. The identical module scored **0.0** here. The reference scored **1.0** in both runs on each seed. Across all 25 continuous error limits on each suite, headroom ranged from 15.231% to 25.872%. The slowest reference run took 99.970 s, giving 4.80× headroom against the measured 480 s budget.

Each of the five metrics has two binding limits. The pooled ratio is the pooled mean divided by its ceiling. The local ratio is the maximum over regimes of each mean divided by its own ceiling. These 10 margins per seed are 15.231% to 19.653%. Two individual nonbinding transport margins on validation (depth 24.15%, joint 25.87%) exceed 24%. Both are below 28%. The independent validation results are retained without retuning those caps.

## System boundary

The single offline entry point still reconstructs nine physically bounded coordinates at 30 Hz. Each suite scores 576 clips, 43,776 states and 8,640 raster frames. Seven additional calls exercise boundaries and sensor response. Four clips repeat in reverse regime order. The worker runs without ground truth or regime metadata. It must stay within 3 GiB peak RSS and two CPU threads. No network or GPU is needed.

The adapted upstream projection, differential and raster functions remain byte-identical through the extension marker. PROVENANCE.md maps the release and local revision. The Docker equivalence test compared both projections, all seven outputs of the renderer on three paths, and zero self-error across 24 clips. This is synthetic surgical simulation. No patient data or claim of clinical performance is involved.

## What changes the inference

The prior winner uses aligned telemetry, sparse smoothing, waveform fitting and correction of distal gain. A rotating registration error now creates apparent translation even with accurate wrist angles. Wrist motion also bends the cable bundle on the other clock. The two effects compete with real transport and jaw motion. Independent camera packet shifts can mimic disparity, timing error or tool displacement. Their variance switches without a flag. An unreliable absolute location can coexist with precise relative marker geometry. These effects overlap the original jumps, queue delays, swaps, occlusions and track corruption.

The reference aligns time and mounting geometry using wrist fiducials, allowing one delayed view. It profiles common packet translations with a variable precision and reassigns stale exposures. A banded trajectory solve estimates a rotating lever, distal calibration and wrist bend terms alongside pose increments, profiling the distal lag. The interface, five original error definitions, narrow public smoke and immutable geometry stay intact. The pooled ceilings are strictly below the average of the local ceilings on every axis. Satisfying each regime just at its limit would fail the pooled checks.

Registration depends on absolute image location, while articulation benefits from relative marker locations. A common image translation affects disparity and hence depth even if tip separation is exact. Increasing the weight on telemetry can suppress spurious motion in missing views while locking the estimate to a displaced mounting point. Stronger temporal smoothing attenuates the measured peaks in acceleration and sharp closure. The strong control meets the pooled acceleration limit while missing the other four. Removing only wrist bend loses joint accuracy in every regime while keeping the other pooled axes except depth inside their limits.

## Calibration and independence

The first pilot exposed an accumulation error in the shared lever estimate. The corrected pilot and full calibration used provisional limits. Development used 173853389 and 341871. The first freeze passed both suites but one local depth margin was 13.69% and one part margin was 28.37%. That initial holdout (152558747698720) became calibration data. The initial receipts and files remain under first-freeze. Three wrist lag misses in the development queue profile motivated allowing one stale head during wrist alignment. The updated alignment fixed those three misses. clocks.log documents residual errors on calibration clips. The reference does not have access to true alignments.

The second freeze passed 44/44 on both seeds. Its validation seed 41469332810652 exposed a 9.88% combined depth margin. The full run remains under second-freeze. The combined profile included a one-frame wrist error and several large axial errors even at correct lags. This seed also became calibration data. The revised combined and pooled depth caps are 0.1305 and 0.1134 mm. This centers the caps near the observed average error divided by 0.80 and 0.82 respectively. The generator, reference and all other caps stayed unchanged. The headroom target describes the measured suites. Sampling variation, especially in depth, precludes guaranteeing those percentages on arbitrary new draws.

Final freeze hashes are in freeze.sha256. A new random seed 171311735641847 was drawn after freezing. The validation copy changes only MASTER_SEED. All task tests run within the same image as the submission with the specified thread caps. The repeat runs reproduce the entire metrics dictionaries exactly. All measured margins below use 100 × (1 − error / ceiling), without rounding before comparisons.

| Scope | Metric | Ceiling | Dev | Margin | Validation | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | part | 0.0292 | 0.02424353 | 16.97% | 0.02372224 | 18.76% |
| pooled | depth_mm | 0.1134 | 0.09191266 | 18.95% | 0.09370939 | 17.36% |
| pooled | joint_rad | 0.00599 | 0.00490850 | 18.06% | 0.00485155 | 19.01% |
| pooled | velocity | 0.00316 | 0.00257893 | 18.39% | 0.00258865 | 18.08% |
| pooled | acceleration | 0.001275 | 0.00105801 | 17.02% | 0.00103522 | 18.81% |
| transport | part | 0.0275 | 0.02223319 | 19.15% | 0.02165018 | 21.27% |
| transport | depth_mm | 0.1125 | 0.08996036 | 20.04% | 0.08533560 | 24.15% |
| transport | joint_rad | 0.00563 | 0.00448413 | 20.35% | 0.00417339 | 25.87% |
| transport | velocity | 0.00347 | 0.00275661 | 20.56% | 0.00273629 | 21.14% |
| transport | acceleration | 0.001655 | 0.00134165 | 18.93% | 0.00127936 | 22.70% |
| closure | part | 0.0268 | 0.02173135 | 18.91% | 0.02091000 | 21.98% |
| closure | depth_mm | 0.1057 | 0.08136520 | 23.02% | 0.08782230 | 16.91% |
| closure | joint_rad | 0.0056 | 0.00456102 | 18.55% | 0.00442110 | 21.05% |
| closure | velocity | 0.00288 | 0.00228153 | 20.78% | 0.00225425 | 21.73% |
| closure | acceleration | 0.000995 | 0.00081021 | 18.57% | 0.00078666 | 20.94% |
| queue | part | 0.0312 | 0.02644787 | 15.23% | 0.02474164 | 20.70% |
| queue | depth_mm | 0.1155 | 0.09280060 | 19.65% | 0.09320612 | 19.30% |
| queue | joint_rad | 0.00563 | 0.00447836 | 20.46% | 0.00452316 | 19.66% |
| queue | velocity | 0.00315 | 0.00251555 | 20.14% | 0.00247215 | 21.52% |
| queue | acceleration | 0.00124 | 0.00099911 | 19.43% | 0.00100321 | 19.10% |
| combined | part | 0.0336 | 0.02656172 | 20.95% | 0.02758714 | 17.90% |
| combined | depth_mm | 0.1305 | 0.10352450 | 20.67% | 0.10847354 | 16.88% |
| combined | joint_rad | 0.0076 | 0.00611050 | 19.60% | 0.00628855 | 17.26% |
| combined | velocity | 0.00343 | 0.00276201 | 19.47% | 0.00289190 | 15.69% |
| combined | acceleration | 0.00133 | 0.00108109 | 18.71% | 0.00107165 | 19.42% |

## Docker evidence

| Run | Reward | Checks | Seconds | Peak worker MiB | Regimes missing a ceiling |
|---|---:|---:|---:|---:|---:|
| archived_replay | 1.0 | 58/58 | 345.063 | 120.9 | — |
| dev | 1.0 | 44/44 | 99.970 | 79.4 | — |
| dev_repeat | 1.0 | 44/44 | 89.023 | 79.4 | — |
| fresh | 1.0 | 44/44 | 76.586 | 79.4 | — |
| fresh_repeat | 1.0 | 44/44 | 71.034 | 79.4 | — |
| r1_winner | 0.0 | 19/44 | 325.219 | 120.9 | 4 |
| strong_competent_baseline | 0.0 | 27/44 | 76.091 | 79.1 | 4 |
| decoupled_or_static | 0.0 | 19/44 | 36.661 | 112.9 | 4 |
| standalone_bypass | 0.0 | 18/44 | 32.192 | 110.8 | 4 |
| nop | 0.0 | 6/41 | 1.403 | 74.3 | — |
| fixed_mount | 0.0 | 19/44 | 72.765 | 79.4 | 4 |
| distal_only | 0.0 | 36/44 | 77.685 | 79.4 | 4 |

The winner was restored from nine inspected edits. The complete replay metrics match the trial dictionary. Both the winner and the strong baseline pass import, boundary, sensor, validity, determinism and budget checks. The strong baseline fits both clocks, the lever and both coupling matrices, identifies delayed packets and uses marginal noise inflation with robust individual marker residuals. The fixed_mount and distal_only controls remove only lever estimation in the trajectory solve or wrist-to-distal coupling respectively. The static control fits a common clock and constant optical calibration over smoothed telemetry. The standalone bypass uses smoothed synchronous telemetry. The nop is the unmodified starter.

| Control | Part | Depth mm | Joint rad | Velocity | Acceleration |
|---|---:|---:|---:|---:|---:|
| r1_winner | 0.1817621 | 1.3891799 | 0.0324966 | 0.0187941 | 0.0028711 |
| strong_competent_baseline | 0.0307848 | 0.1790700 | 0.0079157 | 0.0032575 | 0.0011603 |
| decoupled_or_static | 0.3277282 | 3.0046874 | 0.0836021 | 0.0272753 | 0.0099749 |
| standalone_bypass | 0.5470396 | 1.9247627 | 0.0637654 | 0.0416858 | 0.0096359 |
| fixed_mount | 0.1948089 | 0.6796241 | 0.0114936 | 0.0177375 | 0.0025319 |
| distal_only | 0.0271361 | 0.1153259 | 0.0085538 | 0.0028706 | 0.0010847 |

The detailed failures by regime are in checks.json. All paths below are relative to the private authoring directory. The Docker runner uses a disposable copy of tests and submissions, cleanup traps, CPU and memory caps, and no network. Run verify_receipts.py against the retained files for a non-Docker recheck. The prior B and C reports refer to round 1. Independent round 2 review is pending.

## Reproduction

```bash
set -eu
id=${PWD##*/}
image=bmebench-a-$id:r2
docker build -t "$image" "../../tasks/$id/environment"
trap 'docker rmi -f "$image" || true' EXIT
./audit.sh
./check_ops.sh >r2-results/ops.log
TEST_ROOT="../../easy-pool/${id}__round-1/tests" ./run.sh r1_winner archived_replay
for ctrl in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop fixed_mount distal_only
do
    ./run.sh "$ctrl"
done
for suffix in '' _repeat
do
    ./run.sh oracle "dev$suffix"
    ./run.sh oracle "fresh$suffix" "$(cat r2-results/holdout-seed)"
done
python3 -B verify_receipts.py
```
