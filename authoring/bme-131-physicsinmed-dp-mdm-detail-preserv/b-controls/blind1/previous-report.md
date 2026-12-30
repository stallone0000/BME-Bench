# Role B independent verification

**Ready for C.** Native Harbor 0.28.0 returned 1.0 for the oracle and 0.0 for nop, with zero exceptions. The 600-second limit is 19.23 times the 31.198859-second oracle verification. An offline oracle replay under a 3 GiB Docker cap scored 1.0 with a cgroup peak of 109,031,424 bytes. Minimum headroom was 27.097% for peak magnitude and 27.494% for the worst unseen error on variable0. Both exceed the preferred 15–24% band. I retained the frozen workloads and published limits.

All four required controls scored zero. The independent strong solver missed four mean ceilings and at least one scan in every family. The previously winning adaptive TV control also failed 17 of 20 checks. No numbered round archive was present. I treated the prior report’s successful adaptive baseline as the regression target. Separately, the former author oracle in regression/solution still passes all checks. It is a reference implementation with global phase fitting and edge-adaptive regularization. The suite therefore distinguishes the competing baselines but does not require the newer oracle’s changes.

## Deadline repair and regression test

Removed the 575-second worker rejection and its timeout-specific early return from `tests/check.py`. The monotonic clock now measures elapsed time only. Harbor enforces the published 600 seconds. Initialization still records a failure before evaluation. The other three verifier files, all public files, all scan seeds and all thresholds were unchanged.

The private `b-controls/deadline.sh` test ran all 19 real oracle workers with a simulated parent clock. The last worker was active at 575, 576 and 584 seconds. The suite finished at simulated second 585 with 20/20 and reward 1.0. See `deadline.log`. This checks the disputed interval without waiting ten minutes or changing the shipped verifier.

Both fresh Harbor jobs used task checksum `756a2b25a029553f704f7ca5242fd2e6ab7fff062214e1254606de1047f9e5c9`. The earlier job directories were moved to `b-controls/pre-deadline.*` to preserve comparison data. Running `python3 "$b/confirm.py"` after setting b as below verifies both native receipts, all per-case scores against those earlier jobs, the offline oracle, and the required margins. Every metric and verdict matched. Only timing and memory measurements were excluded from the case comparison.

## Independent design and audit

I matched all eleven public hashes and read the public contract, code, notice and image definition first. No identifying paper or machine details appeared. The license links and anonymous attribution are retained. The arm64 imaging base inherits root. Both the contract and task configuration require CPU execution with zero GPUs. The supplied operators preserve multicoil complex FFTs, a structured patch lift and rank projection, weighted predictor and corrector steps, and phase-corrected measured samples. After freezing the verifier I checked the upstream checkout and operator mapping against the private provenance record. The system is a genuine adapted MR reconstruction loop.

The original verifier was set aside unread. The replacement has its own generator and double precision forward model. The freeze manifest is in `b-controls/frozen.sha256`. Each scan uses one independently seeded subpixel phantom with curved boundaries, cavities, small inclusions, a fine high-signal track and smooth complex phase. Seeds are 921713 + 101 times the zero-based table row + replica index 0 through 2. The contract leaves noise and density open. These are my choices for compliant workloads.

| Family | Grid | Coils | Shots | Peripheral sampling | Main SD before coil scaling | Navigator SD | Spike probability |
|---|---|---:|---:|---|---:|---:|---:|
| compact | 32 × 36 | 6 | 2 | 82% | .00055 | .004 | .001 |
| oblique | 58 × 46 | 8 | 5 | 71%, diagonal shot assignment | .00070 | .009 | .003 |
| periodic | 64 × 72 | 10 | 6 | two thirds, row, column or diagonal | .00063 | .008 | .002 |
| impulses | 60 × 56 | 9 | 4 | 78% | .00068 | .007 | .009 |
| navigator | 72 × 68 | 8 | 9 | 79%, last shot at all three bounds | .00060 | .016 | .002 |
| variable | 80 × 84 | 12 | 7 | 42–98% radial | .00078 | .009 | .003 |

Every scan has equal weight. The twenty reported checks comprise eighteen scan maxima, one six-axis mean check and a fresh byte replay of oblique1. Submission integrity gates all scoring. The parent computes the six metrics and peak with private support, spike and phase truth. The independent truth check in `b-controls/truth.txt` verifies the acquisition mask, normalized maps and spike exclusion. Even a perfect reconstruction gives nonzero inlier residuals from 0.005433455239 to 0.011023372639.

The grader copies only regular, size-bounded files with matching fixed hashes and starts a separate unprivileged interpreter per scan in a read-only directory. The fixed engine validates ranges and shapes. Wrappers check one projection and 150 calls each to the prior, reverse mean and receiver. Malformed submissions and outputs fail closed. The contract defines no behavior for malformed scanner input, so every scored input is valid. The process monitor samples the worker high-water mark and cgroup working set against 3 GiB. Harbor alone enforces the 600-second suite deadline. The shell writes a zero reward and an interrupted-run JSON record before starting any workers. This is instrumentation for ordinary Python submissions. It cannot guarantee containment of hostile in-process code or detection of every transient allocation.

## Controls and Harbor 0.28.0

The bypass replaces the engine with a standalone adjoint and fails integrity. The naive solver fits bounded navigator phases once and trusts all measurements. The independent strong implementation jointly refines bounded shot parameters by robust Gauss–Newton updates, anneals residual weights, applies SENSE projections, suppresses background and smooths phase locally. Adaptive replays the previously winning complex TV strategy. Archived replays the previous reference separately. Docker controls used two cores and disabled networking. Harbor ran both agents in fresh jobs using the shared main-container verifier. Manual times below are internal grader times. Harbor times use the trial verifier timestamps. Reserve is 100 × (1 − measured / ceiling). Comparisons use unrounded values.

| Run | Reward | Passed | Failed | Seconds | Harbor exceptions |
|---|---:|---:|---:|---:|---:|
| Harbor oracle | 1.0 | 20 | 0 | 31.198859 | 0 |
| Harbor nop | 0.0 | 1 | 19 | 14.820493 | 0 |
| nop | 0.0 | 1 | 19 | 16.238 | — |
| standalone-bypass | 0.0 | 0 | 1 | 0.000 | — |
| naive | 0.0 | 1 | 19 | 26.885 | — |
| strong-competent-baseline | 0.0 | 3 | 17 | 42.476 | — |
| adaptive | 0.0 | 3 | 17 | 48.304 | — |
| archived | 1.0 | 20 | 0 | 39.816 | — |

| Axis | Ceiling | Oracle | Reserve | Strong | Adaptive | Archived oracle |
|---|---:|---:|---:|---:|---:|---:|
| Magnitude mean | 0.00385 | 0.001753357227 | 54.458% | 0.005586304210 | 0.005577536525 | 0.001948347449 |
| Detail mean | 0.0164 | 0.007023232789 | 57.175% | 0.014981984223 | 0.025207542378 | 0.007907150400 |
| Unseen mean | 0.0156 | 0.008547267559 | 45.210% | 0.027170911131 | 0.029656702473 | 0.009676519205 |
| Calibration mean | 0.0048 | 0.002407357427 | 49.847% | 0.006895066029 | 0.007462808872 | 0.002737694064 |
| Air mean | 0.000435 | 0.000251531227 | 42.177% | 0.000964013815 | 0.000363540285 | 0.000247369515 |
| Inlier mean | 0.0122 | 0.007471119768 | 38.761% | 0.009172434496 | 0.008775965265 | 0.007515987843 |
| Magnitude max | 0.00531 | 0.002207653457 | 58.425% | 0.029757828357 | 0.006883805456 | 0.002482327305 |
| Detail max | 0.0237 | 0.008872538551 | 62.563% | 0.073448313635 | 0.029997289050 | 0.009943753837 |
| Unseen max | 0.0214 | 0.015516373802 | 27.494% | 0.134458968872 | 0.046504715921 | 0.018145346412 |
| Calibration max | 0.00672 | 0.004144701065 | 38.323% | 0.029978975198 | 0.010014036537 | 0.005243379398 |
| Air max | 0.000755 | 0.000324013385 | 57.084% | 0.001749120945 | 0.000455553351 | 0.000317951408 |
| Inlier max | 0.0221 | 0.010722481879 | 51.482% | 0.025904416087 | 0.011644932632 | 0.010765794362 |
| Peak max | 1.12 | 0.816518299654 | 27.097% | 0.817046564863 | 0.815617537704 | 0.816232358921 |

| Scan | Oracle failures | Strong failures | Adaptive failures | Archived oracle failures |
|---|---|---|---|---|
| compact0 | pass | Air | Unseen, Calibration | pass |
| compact1 | pass | pass | Unseen, Calibration | pass |
| compact2 | pass | pass | Unseen, Calibration | pass |
| oblique0 | pass | Air | Magnitude, Detail, Unseen, Calibration | pass |
| oblique1 | pass | Air | Magnitude, Detail, Unseen, Calibration | pass |
| oblique2 | pass | Air | Magnitude, Detail, Unseen, Calibration | pass |
| periodic0 | pass | Magnitude, Detail, Unseen, Calibration, Air, Inlier | Magnitude, Detail, Unseen, Calibration | pass |
| periodic1 | pass | Air | Magnitude, Detail, Unseen | pass |
| periodic2 | pass | Air | Magnitude, Detail, Unseen, Calibration | pass |
| impulses0 | pass | Air | Magnitude, Detail, Unseen | pass |
| impulses1 | pass | Air | Magnitude, Detail, Unseen | pass |
| impulses2 | pass | Air | Detail, Unseen, Calibration | pass |
| navigator0 | pass | Air | Detail, Unseen | pass |
| navigator1 | pass | Air | pass | pass |
| navigator2 | pass | Magnitude, Detail, Unseen, Calibration, Air, Inlier | pass | pass |
| variable0 | pass | Unseen, Air | Magnitude, Detail, Unseen, Calibration | pass |
| variable1 | pass | Unseen, Air | Magnitude, Detail, Unseen | pass |
| variable2 | pass | Unseen, Air | Magnitude, Detail, Unseen, Calibration | pass |

oracle 82700 KiB  
strong-competent-baseline 92188 KiB  
adaptive 92592 KiB  
archived 83116 KiB

## Reproduction

From the repository root, run the following commands for the controls. For the native pair use the prescribed Harbor command with the oracle and nop agents and the task-specific job names under `synth/b-verify-jobs`. The saved logs and raw case data in `b-controls` retain full precision. The report tables can be rebuilt with `python3 "$b/table.py"` after both native jobs complete.

```bash
id=bme-131-physicsinmed-dp-mdm-detail-preserv
b=authoring/$id/b-controls
sha256sum -c "$b/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for mode in nop standalone-bypass naive strong-competent-baseline adaptive archived
do
  "$b/run.sh" "$mode"
done
"$b/probes.sh"
bash "$b/deadline.sh"
docker rmi -f bmebench-b-$id:verify || true
```

Additional probes for an exception, NaNs, stdout and a malformed estimate shape all returned zero and produced parseable failure records. The public task leaves networking at the Harbor default. No verifier code fetches external resources. Both trials completed normally.
