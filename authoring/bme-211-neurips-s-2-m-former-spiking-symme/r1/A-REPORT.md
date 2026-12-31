# Role A • Round 1 • Wearable auditory EEG receiver

## Transition and source record

The active task is a single integrated inverse problem. I read the prior B report in full before editing. The B and C reports in this directory describe Round 0. The current verifier is a development verifier adapted from the archived harness. Role B still needs to perform independent blind validation on the new public contract.

I verified the local upstream checkout at `cd851f1a0bcc44b797777e57798c00a2cb3f3400`. See PROVENANCE.md for the paper, file and equation crosswalk and the original redistribution caveat. The frozen circuit remains byte-identical to the archived environment. In particular, the channel-normalized charging rule, spike reset, SGCM gate, MPTM local and shared pooling, and two passes of Branch_Block.forward retain their roles in the evaluated outputs. The verifier uses its own copy of the instrument. EEG acquisition, range changes, reference pickup and source uncertainty are synthetic benchmark extensions. This task makes no patient performance or clinical safety claim.

## Why the old solution fails

The winning trial used a synchronized anchor reconstruction, iterative offset alignment, contact inference with withheld observations, banded smoothing, scale correction and ranked ensemble draws. I reconstructed the two edited files in a-controls/r0_winner from its actual recorded commands. Before changing the driver I replayed them against the archived suite. The replay scored 50/50 and matched every pooled and individual loss exactly, including unrounded values. See r1/replay.json, r1/reconstruction.log and r1/replay_check.py. The same files are copied unchanged into the Round 1 image.

The master bank remains on time but no bank is calibrated in amplitude packet by packet. Three gain ranges with jitter act on both signal and electrode noise. A downstream reference process with drifting power and unknown nonuniform spatial coupling adds correlated error on the observation clock. Treating these errors as electrode faults changes contact probabilities and the estimated source geometry. A packet-wide scale mistake also changes entropy, threshold crossings and the fused response. The solver receives no telemetry, clean warmup, regime identifier or calibration labels.

## Reference design and checks

The oracle synchronizes from pairwise bank projections and profiles out one reference amplitude per bank and row. A joint discrete search over four range choices uses the shared packet interior, source innovations and input-referred noise. Iteration alternates contact smoothing, reference topography regression, clock correction and a banded source solve. Four paired perturbations of the information factor give eight centered histories. All operations use only the public recording. The fixed seed controls integration draws only.

The six regimes cover slow high-amplitude pickup, low-range operation, asymmetric bridging, ocular and line bursts, intermittent transmission and fast broadband activity. F and M apply opposite 3-to-1 warning and miss costs to the same conditional squared probability errors. Raising contact confidence helps one class and harms the other. C and E use absolute errors so a rare packet slip cannot dominate an entire batch as easily as with squaring. S and U use mean squared error after ensemble averaging in the frozen circuit. The same eight histories must satisfy all taps and retain the reported mean. All six pooled ceilings and 36 individual ceilings are inclusive. No hidden threshold is applied to a latent gain, coupling, clock estimate or internal circuit state.

This is offline processing within each recording. The resource constraint is a two-CPU budget, a 3072 MiB receiver RSS limit, 480 seconds for the batch, 90 seconds for interface probes and 600 seconds for all verification. The public driver now checks input and estimate preservation and individual output dtypes before concatenation for every scored recording. The independent verifier checks the frozen bytes, the files, centering, bounds, and deterministic reproduction under whole-history permutation. Private probes and workloads remain outside the public environment. The harness measures functional correctness and assumes the documented isolation rules for submitted code.

## Calibration record

An early six-recording-per-regime holdout at base 578319298 passed 56/56 but had 10.5% headroom on missed faults in low gain. It became calibration data. I increased replication to reduce the variation in state-run counts. A ten-recording pilot with base 360774980 also passed 80/80 but showed 11.3% raw warning headroom in asymmetric bridging. Both pilot bases are excluded from the fresh validation claim. I retained the two conditional errors and applied opposing class costs in the final contract. This makes each operating profile sensitive to both warning fatigue and overlooked faults. The two profiles are invertible as a pair. Raw warning and miss errors can be recovered as (3F − M)/2 and (3M − F)/2. The 15–24% target applies to the scored losses and their binding individual limits.

The final suite contains 60 recordings of 1,536 rows and three short probes with one repeat. Each population has ten independent recordings. The base seed and the base plus 9,000 for probes change together on validation. An untouched validation batch was drawn after freezing the task. Margins below are 100 × (1 − loss / ceiling), with unrounded comparisons. For each axis the binding regime is the smallest individual margin. All individual margins are included for audit.

### Development, base 810000

| Headroom | F | M | C | E | S | U |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 20.97% | 21.40% | 18.36% | 18.31% | 18.49% | 18.58% |
| slow_motion | 19.60% | 20.49% | 17.89% | 20.81% | 18.99% | 18.70% |
| low_range | 21.86% | 23.71% | 21.25% | 23.26% | 20.40% | 22.44% |
| asymmetric_shunts | 25.44% | 20.64% | 18.61% | 19.61% | 20.26% | 18.69% |
| blink_and_mains | 23.42% | 25.50% | 19.65% | 20.03% | 19.69% | 19.96% |
| intermittent_link | 22.11% | 23.84% | 19.07% | 19.92% | 20.57% | 19.03% |
| broadband_pickup | 22.52% | 22.44% | 19.56% | 19.47% | 20.22% | 21.27% |
| Tightest individual | 19.60% | 20.49% | 17.89% | 19.47% | 18.99% | 18.69% |

### Fresh validation, base 779383851

| Headroom | F | M | C | E | S | U |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 20.32% | 20.68% | 18.39% | 17.86% | 18.91% | 18.78% |
| slow_motion | 23.89% | 24.68% | 21.08% | 18.85% | 22.61% | 22.03% |
| low_range | 19.38% | 20.48% | 19.96% | 20.32% | 21.17% | 19.61% |
| asymmetric_shunts | 22.59% | 23.12% | 19.02% | 21.59% | 19.45% | 20.03% |
| blink_and_mains | 23.27% | 22.82% | 17.44% | 16.62% | 18.32% | 18.93% |
| intermittent_link | 18.56% | 18.59% | 19.17% | 20.80% | 20.07% | 20.07% |
| broadband_pickup | 23.21% | 22.28% | 19.48% | 22.25% | 20.90% | 20.59% |
| Tightest individual | 18.56% | 18.59% | 17.44% | 16.62% | 18.32% | 18.93% |

## Docker verification

| Receiver | Reward | Checks | Regimes missed | Batch seconds | Total seconds | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 80/80 | 0 | 53.23 | 74.49 | 703.2 |
| repeat | 1.0 | 80/80 | 0 | 44.77 | 66.81 | 701.0 |
| val-779383851 | 1.0 | 80/80 | 0 | 43.60 | 64.65 | 702.3 |
| r0_winner | 0.0 | 68/80 | 6 | 172.81 | 201.77 | 796.3 |
| strong_competent_baseline | 0.0 | 68/80 | 6 | 43.69 | 64.11 | 700.0 |
| decoupled_or_static | 0.0 | 68/80 | 6 | 3.50 | 22.92 | 613.7 |
| standalone_bypass | 0.0 | 75/80 | 0 | 48.25 | 68.69 | 613.7 |
| nop | 0.0 | 3/80 | no output | 1.77 | 9.53 | 613.9 |
| point | 0.0 | 72/80 | 6 | 41.52 | 64.64 | 701.6 |

| Pooled losses | F | M | C | E | S | U |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.030347 | 0.033485 | 0.101231 | 0.022466 | 0.034072 | 0.061880 |
| repeat | 0.030347 | 0.033485 | 0.101231 | 0.022466 | 0.034072 | 0.061880 |
| val-779383851 | 0.030598 | 0.033791 | 0.101197 | 0.022588 | 0.033898 | 0.061728 |
| r0_winner | 0.669517 | 0.264448 | 1.884370 | 0.809273 | 0.258417 | 11.740121 |
| strong_competent_baseline | 0.149609 | 0.082221 | 0.165407 | 0.046294 | 0.049518 | 0.153356 |
| decoupled_or_static | 0.310000 | 0.210000 | 0.938281 | 0.261289 | 0.271948 | 2.532234 |
| standalone_bypass | 0.030347 | 0.033485 | 0.101231 | 0.022466 | 0.034072 | 0.061880 |
| point | 0.030347 | 0.033485 | 0.101231 | 0.024723 | 0.048790 | 0.078876 |

The two development runs matched exactly across pooled losses and all individual scores. The slowest oracle took 74.49 s end to end (8.05× time margin). The slowest receiver took 53.23 s (9.02×). Both smoke runs returned the expected instrument shapes. Raw JSON and timings are in r1/final. The development and fresh results are finite-sample evidence. They do not guarantee the same margins for every possible hidden population.

* The archived winner and strong baseline completed normally with valid output. Both failed all six regimes. The strong baseline keeps the complete clock and range search, contact inference, temporal smoothing and uncertainty propagation. It uses a single available-pair PCA estimate of reference coupling instead of updating it conditionally. This is a practical one-pass calibration strategy.
* The static estimate uses a masked, prior-averaged lead and ridge inversion. It reports the contact prior. The standalone converter runs the same mathematical estimator as the oracle outside the class. It matches the oracle's pooled losses but fails the frozen driver and class interface checks. The untouched starter raises NotImplementedError. The extra point control repeats the recovered mean eight times and isolates the need for propagation.
* To reproduce from this authoring directory, run `./run build`, `r1/validate.sh oracle repeat val-779383851 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop point` and `python3 r1/check.py`. The wrapper pins two CPUs and all four thread limits, disables networking, uses --rm and cleans up on interruption. Remove only `bmebench-a-bme-211-neurips-s-2-m-former-spiking-symme:r1` when finished. The private full-task hashes in r1/frozen.sha256 include tests and oracle. The public handoff lists only the seven agent-visible files.

## Disposition

Ready for independent Role B review. The active task, anonymous public handoff and final evidence refer to Round 1.
