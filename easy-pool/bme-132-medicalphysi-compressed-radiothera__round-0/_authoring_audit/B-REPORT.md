# Independent grading report · round 0

## Decision

The task is ready for Role C. Both native Harbor 0.28.0 trials finished with zero exceptions. The oracle passed 12 of 12 and nop passed 0 of 12. All five independent controls earned zero. There was no earlier round winner to replay.

| Native agent | Reward | Verifier seconds | Passed | Failed |
|---|---:|---:|---:|---:|
| oracle | 1.0 | 13.631727 | 12 | 0 |
| nop | 0.0 | 2.526814 | 0 | 12 |

The 600 s timeout gives 44.01 times the measured oracle duration. The internal timeout sends TERM at 548 s and KILL two seconds later. The verifier samples aggregate resident memory every 100 ms against 3 GiB. Oracle peak was 377,470,976 bytes. Sampling can miss shorter spikes and counts shared pages more than once. Manual controls and replay also used Docker's 3 GiB memory limit, two CPUs and disabled networking.

## Role C finding B1 resolved

Previously, the starter raised a fluence exception on case 0 and left twelve placeholder rows. The repaired loop evaluates a zero plan through the fixed lifted dose model and the dense reference. Each zero plan fails fluence, target floor and coverage. The verifier marks zero dose explicitly and omits the undefined discrepancy ratio. It pools a metric only when all twelve values exist. A finite negative or over-cap plan fails its own row before assignment to the nonnegative variable. Worker and infrastructure failures still leave the suite incomplete and reward zero.

The refreshed native trials under `synth/b-verify-jobs` have these results. Both match all offline replay case records. Every oracle case also matches the saved pre-repair oracle. The generator, framework, thresholds and valid-plan scoring remain unchanged.

| Agent | Trial suffix | Complete | Families with two outcomes | Rows with metrics | Incomplete | Metrics per row |
|---|---|---|---:|---:|---:|---:|
| oracle | KkpGEV2 | true | 6 | 12 | 0 | 6 |
| nop | hXQZyqN | true | 6 | 12 | 0 | 5 |

The private regression check in `b-controls/receipts.py` validates both Harbor rewards, completeness, issue codes, replay equality, timing, sampled memory and headroom. Its output is in `b-controls/receipts.log`.

## Independence and execution

I verified all nine public SHA-256 entries, the anonymous Apache license, the authorized ARM64 physics-robotics base and its default root user. No identifying strings or contract conflicts surfaced. The original blind grading pass archived the previous tests in b-controls/preexisting-tests and froze the independent replacement before solution review. This repair began with the public files and verified all eight prior test hashes before editing. The initial run gave pooled burden 0.38670949381384423 against 0.402. To restore headroom I increased beam output and organ spacing and increased the sparse threshold to stress compression. I also routed predicted dose through the frozen lifted framework expression and tightened worker shutdown. The public contract and ceilings stayed fixed. The final hashes are in b-controls/frozen.sha256.

The private source record maps the adapted split and lifted model to CompressRTP commit 867ff1632026b9d25ae9ea84ca2a5612b2a076a9. The parent verifies both framework prefixes and the empty initializer, computes the seeded sparse split and residual, keeps the original CSR indices, and assigns x and Wx to the fixed model for independent prediction. Full dose uses the original dense operator. Candidate use of create_problem remains optional. The parent takes a fresh Python source snapshot, runs two unprivileged workers under distinct UIDs and accepts only fixed-size numeric buffers. No case output is loaded from the workspace. This tests the specified interfaces under the contract's no-tampering rule. It cannot certify that arbitrary root code never used a covert channel.

## Hidden workload

Each row contributes two equal-weight cases. Seeds are 82139 + 317 times the zero-based case index. Every case varies voxel samples, field angles, depth attenuation, beamlet gain, scatter, penumbra and represented volumes. The pair changes fraction dose, orientation, threshold and rank. Dimensions range from 480 to 980 voxels and 112 to 200 beamlets. These are synthetic numerical tests with no clinical validation.

| Cases | Family | Physical challenge |
|---|---|---|
| 0–1 | Lateral | Adjacent lateral organ and four-field overlap |
| 2–3 | Superior | Superior displacement and transposed field dimensions |
| 4–5 | Oblique | Strongly tilted rays through competing structures |
| 6–7 | Thin target | Flattened ellipsoid on shallow rectangular fields |
| 8–9 | Volume shift | High variance in voxel volumes and organ moments |
| 10–11 | Wide field | Long horizontal grid and highest rank, reaching 12 |

Checks include strict machine bounds, signed factor and storage limits, full and predicted voxel maxima and weighted organ means, predicted nonnegativity, inclusive target floor and count coverage, normalized field and sensitivity banks, and direction-specific within-field differences. All twelve worst-case tests and both pooled and worst ceilings are mandatory for each metric. Invalid shapes, NaN and abrupt worker exit each yielded a valid 0.0 result in additional fault injections.

## Discrimination

| Control | Pass | Fail | Reward | Evidence |
|---|---:|---:|---:|---|
| nop | 0 | 12 | 0.0 | Zero fluence measured on all twelve cases |
| standalone-bypass | 0 | 12 | 0.0 | Compiles, replaces immutable optimization framework |
| static | 0 | 12 | 0.0 | Uniform target-normalized plan violates organ means and burden |
| strong | 0 | 12 | 0.0 | Sensitivity fails in all six families |
| refit | 0 | 12 | 0.0 | Both pooled sensitivity and discrepancy fail |

Counts include suite-wide failures. The framework bypass was rejected before any workload ran, so its twelve failed slots are incomplete. The other four controls each completed all twelve workloads. The strong control alternates masked randomized SVD and nonnegative primary updates twelve times, solves a smooth constrained quadratic program with active voxel cuts and organ reserves, applies a minimum-norm correction along its estimated plan and replans. The extra refit control optimizes sparse amplitudes against kernel, field, organ and plan responses with bounded L-BFGS-B. It passes the individual limits on case 11, but fails the suite. Case 0 alone reproduces the strong solver's sensitivity failure with 0.012232306188294045 against 0.00405 and oracle 0.002211620006707064.

## Ceiling comparison

Headroom is 100 times the difference between the ceiling and oracle, divided by the ceiling. Values below use the native oracle and the manual controls.

| Metric | Statistic | Ceiling | Oracle | Strong | Refit | Headroom |
|---|---|---:|---:|---:|---:|---:|
| kernel | pooled | 0.0367 | 0.02496842625429253 | 0.021072104088009688 | 0.026822152577742633 | 31.97% |
| kernel | worst | 0.0385 | 0.028097581599557876 | 0.023831295431107284 | 0.02990150285443903 | 27.02% |
| fields | pooled | 0.0108 | 0.0026974079363415817 | 0.011520312526501994 | 0.0068351329450563785 | 75.02% |
| fields | worst | 0.0122 | 0.003390331287013757 | 0.013672670649970367 | 0.008470055207286975 | 72.21% |
| sensitivity | pooled | 0.00351 | 0.001560605998340993 | 0.009673900982902203 | 0.0044678222570539786 | 55.54% |
| sensitivity | worst | 0.00405 | 0.002211620006707064 | 0.012916098969163292 | 0.005303001708006658 | 45.39% |
| discrepancy | pooled | 0.000543 | 0.00014378099521667958 | 0.000391544113003071 | 0.0013701264529179143 | 73.52% |
| discrepancy | worst | 0.000622 | 0.0002312877770487351 | 0.0009146336501390942 | 0.0024485670411647014 | 62.82% |
| target | pooled | 0.0466 | 0.014741427728063167 | 0.01365124425033444 | 0.013625793542765064 | 68.37% |
| target | worst | 0.065 | 0.017034667919102315 | 0.016040728407944817 | 0.015995798246829365 | 73.79% |
| burden | pooled | 0.402 | 0.3136020501129509 | 0.3160387537455203 | 0.31612403599743705 | 21.99% |
| burden | worst | 0.438 | 0.3379869359009565 | 0.3405188048267059 | 0.34067066803893553 | 22.83% |

## Reproduction

From the benchmark root use the commands below. The Harbor script recreates the two named job directories in synth/b-verify-jobs. The direct Docker oracle replay matched all per-case measurements exactly. Manual control logs and scripts are in b-controls.

```bash
id=bme-132-medicalphysi-compressed-radiothera
b=authoring/$id/b-controls
sha256sum -c "$b/frozen.sha256"
docker build -t "bmebench-b-$id:verify" "tasks/$id/environment"
bash "$b/run.sh" nop standalone-bypass static strong refit nan malformed crash oracle
docker rmi -f "bmebench-b-$id:verify" || true
bash "$b/harbor.sh" oracle nop
python3 "$b/receipts.py"
```

