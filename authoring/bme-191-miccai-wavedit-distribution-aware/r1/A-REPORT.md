# Round 1 engineering and discrimination report

## Scope

The Round 0 Role B report was read in full. The archived verifier allowed substantial margin, particularly on accumulated risk. The winning method could spend its entire budget on one diagonal Gaussian contraction with a fitted mixture correction. The prior task and reports remain archived. This report covers the new Role A Docker checks. Independent Role B and Harbor audits remain separate.

This is a single conditional synthesis task on synthetic registered T1 phantoms. The authorized imaging image runs the small CPU path, two cores and zero GPUs. See PROVENANCE.md for source boundaries. The driver performs real Haar analysis, energy augmentation, heteroscedastic scoring and signed inverse reconstruction. The mode head and progressive acquisition protocol are local engineering extensions. No trained checkpoint, patient data or clinical validation is implied.

Each subject has three irreversible commits. New Cartesian phase encodes constrain successively larger subspaces. Previous synthesis errors and confidence change the next atlas. The native wavelet risk memory also changes the velocity inside each preview. The evaluator advances separate candidate and reference streams and releases only the present data through a tensor pipe. Each preview has its own cap of 32 calls. Changing the candidate cannot change the dense targets. There is one dummy smoke fixture and no test workload in the image.

The main process checks source digests and owns the service, input generation, dense targets and scoring. The worker checks objective accuracy, source entry points, strided inputs, finiteness, immutability and thread count. Acquired parity consistency and free-mode displacement are checked after reconstruction and at the monitor time. An invalid commit stops that study. A repeated initial preview after other studies checks independence. This functional separation assumes compliance with the rules for evaluator access. It is not a security boundary against a malicious root user.

## Numerical checks

The oracle works in half-FOV sum/difference coordinates, enforces the measured path, and integrates the standardized free-mode displacement with a local polynomial and the exact Gaussian Jacobian factor. The memory predictor retains its exponential decay. Deferred corrections use later samples within the same preview. Terminal memory uses the interpolated velocity with a separate convolution quadrature. The monitor, image and memory share all 32 service calls.

The independent state integrator in tests/reference.py uses the 12-stage eighth-order DOP853 formula on the original folded coefficient and native memory equations, with 14 steps before the monitor and 18 after it. A 768 versus 384 evaluation refinement across 18 sequential previews gave peak changes of 4.69e-11, 4.68e-9, 4.28e-10 and 2.28e-9 or less in intensity, detail, monitor and memory. See records/r1/refine.log. The worst relative discrepancy was below 0.2% of the matching regime ceiling.

The rectangular FFT check in records/r1/physics.log recovered all four parity projections to 1.84e-15 or better. Perturbing memory and removing depth coupling separately changed the velocity by RMS 0.00505 and 0.0784. Resetting previous memory changed the next atlas by RMS 0.00986.

## Calibration and deterministic runs

Two studies per regime give 36 previews. Base development seeds 9012 and 5721 and calibration pilots 4886 and 67188 used a distinct offset for each regime. The final seed pair 941913156 and 2639599577 was drawn independently after freezing the task files and limits. Only the seed line differs in r1/fresh.py. Each suite ran twice in fresh containers. Corresponding results, including all per-preview errors, calls and hard constraints, agree exactly except for resource measurements. Interleaved replay error was zero. The time limit is 600 seconds with a 540 second inner watchdog.

| Run | Passed | Reward | Seconds | Timeout multiple | RSS sum MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle-dev-1 | 46/46 | 1.0 | 65.109 | 9.22× | 1160.4 | 714.5 |
| oracle-dev-2 | 46/46 | 1.0 | 48.120 | 12.47× | 1160.9 | 713.4 |
| oracle-fresh-1 | 46/46 | 1.0 | 67.120 | 8.94× | 1160.6 | 712.3 |
| oracle-fresh-2 | 46/46 | 1.0 | 55.455 | 10.82× | 1160.5 | 717.5 |

Headroom is 100 × (1 − error / ceiling). It ranges from 16.61% to 22.62% across all 28 continuous locks on both suites. The pooled measurement is the mean over 36 previews. Every other row uses the largest of six preview errors in that regime. Calls, equality checks and physical invariants are hard constraints.

| Lock | Axis | Ceiling | Dev | Margin | Fresh | Margin | Strong control |
|---|---|---:|---:|---:|---:|---:|---:|
| pooled | intensity | 3.28e-06 | 2.64892e-06 | 19.24% | 2.66297e-06 | 18.81% | 2.90879e-06 |
| pooled | detail | 4.9e-05 | 3.94725e-05 | 19.44% | 3.93886e-05 | 19.62% | 0.000127834 |
| pooled | monitor | 2.05e-05 | 1.6515e-05 | 19.44% | 1.65595e-05 | 19.22% | 1.71324e-05 |
| pooled | memory | 1.31e-06 | 1.05515e-06 | 19.45% | 1.06082e-06 | 19.02% | 5.43547e-06 |
| standard | intensity | 2.3e-06 | 1.86469e-06 | 18.93% | 1.83642e-06 | 20.16% | 3.26861e-06 |
| standard | detail | 5.91e-05 | 4.77379e-05 | 19.23% | 4.76553e-05 | 19.36% | 0.000161296 |
| standard | monitor | 1.79e-05 | 1.44277e-05 | 19.40% | 1.43606e-05 | 19.77% | 2.01782e-05 |
| standard | memory | 1.51e-06 | 1.21359e-06 | 19.63% | 1.22894e-06 | 18.61% | 7.46108e-06 |
| cortical | intensity | 1.86e-06 | 1.46394e-06 | 21.29% | 1.46137e-06 | 21.43% | 3.59556e-06 |
| cortical | detail | 9.64e-05 | 7.77734e-05 | 19.32% | 7.73212e-05 | 19.79% | 0.000267426 |
| cortical | monitor | 1.41e-05 | 1.13776e-05 | 19.31% | 1.11628e-05 | 20.83% | 2.21627e-05 |
| cortical | memory | 5.59e-06 | 4.52784e-06 | 19.00% | 4.66152e-06 | 16.61% | 2.41322e-05 |
| focal | intensity | 2.99e-06 | 2.35828e-06 | 21.13% | 2.47623e-06 | 17.18% | 3.1205e-06 |
| focal | detail | 4.5e-05 | 3.63734e-05 | 19.17% | 3.57111e-05 | 20.64% | 0.000134547 |
| focal | monitor | 1.97e-05 | 1.57621e-05 | 19.99% | 1.63009e-05 | 17.25% | 1.96996e-05 |
| focal | memory | 1.57e-06 | 1.27224e-06 | 18.97% | 1.29273e-06 | 17.66% | 7.69579e-06 |
| thick | intensity | 2.65e-06 | 2.17216e-06 | 18.03% | 2.05054e-06 | 22.62% | 2.89074e-06 |
| thick | detail | 4.05e-05 | 3.24516e-05 | 19.87% | 3.27111e-05 | 19.23% | 9.78964e-05 |
| thick | monitor | 2.19e-05 | 1.77961e-05 | 18.74% | 1.72135e-05 | 21.40% | 1.77754e-05 |
| thick | memory | 9.04e-07 | 7.29976e-07 | 19.25% | 7.22751e-07 | 20.05% | 3.68075e-06 |
| noisy | intensity | 8.27e-06 | 6.79751e-06 | 17.81% | 6.71231e-06 | 18.84% | 4.29546e-06 |
| noisy | detail | 3.63e-05 | 2.90591e-05 | 19.95% | 2.89537e-05 | 20.24% | 8.04149e-05 |
| noisy | monitor | 4.51e-05 | 3.65504e-05 | 18.96% | 3.65541e-05 | 18.95% | 2.58494e-05 |
| noisy | memory | 1.21e-06 | 9.83459e-07 | 18.72% | 9.69886e-07 | 19.84% | 1.81379e-06 |
| multiscale | intensity | 4.59e-06 | 3.76465e-06 | 17.98% | 3.75927e-06 | 18.10% | 3.56446e-06 |
| multiscale | detail | 5.18e-05 | 4.18452e-05 | 19.22% | 4.173e-05 | 19.44% | 0.000138228 |
| multiscale | monitor | 2.75e-05 | 2.25206e-05 | 18.11% | 2.26584e-05 | 17.61% | 2.13845e-05 |
| multiscale | memory | 1.78e-06 | 1.43986e-06 | 19.11% | 1.42126e-06 | 20.15% | 6.88079e-06 |

## Controls

All six are under a-controls. Every installer ran against the frozen development task. The JSON files and corresponding Docker logs in records/r1 use the suffix -dev-1. The last four columns are pooled errors.

| Control | Reward | Passed | Failed regimes | Intensity | Detail | Monitor | Memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 3/22 | 6/6 | — | — | — | — |
| adapted_winner | 0.0 | 39/46 | 6/6 | 0.00016155 | 0.0059641 | 0.00085775 | 0.0010007 |
| strong_competent_baseline | 0.0 | 39/46 | 6/6 | 2.9088e-06 | 0.00012783 | 1.7132e-05 | 5.4355e-06 |
| decoupled_or_static | 0.0 | 39/46 | 6/6 | 0.0034318 | 0.10868 | 0.021782 | 0.0011736 |
| standalone_bypass | 0.0 | 0/1 | preflight | — | — | — | — |
| nop | 0.0 | 0/1 | preflight | — | — | — | — |

The archived winner was recovered from the logged objective heredoc, full sampler snapshot, final scripted edit and final two-hunk patch. Its source hashes and recovery details are in a-controls/r0_winner/README.md. Against the Round 0 workspace the recovered files scored 1.0 on all 22 archived checks. The archived and replayed JSON match after removing time and peak RSS. On Round 1 the unchanged pair compiled, passed preflight and replay, and used 32 valid queries on every first preview. All 12 initial commits violated both measured-line consistency and memory bounds. Peak measured residuals ranged from 4.88e-5 to 4.38e-2 against 1e-9.

The adapted winner retains that solver's clock, prediction and deferred state integration. It enforces exact measured modes, uses native risk feedback with exponential prediction and a linear forcing correction, and returns terminal memory. The strong baseline uses a normalized fourth-order Adams predictor and corrector with a log time grid, exact monitor node, exponential memory quadrature and 32 evaluations. It fails detail and memory in every regime. The static control runs the oracle with zero feedback at query time and still estimates terminal memory. All three complete all physical checks. The standalone solver implements the strong method with separate two-tap transforms and agrees to 1e-15 on the operator check. It leaves the required modules untouched and fails preflight, as does the unchanged starter.

## Reproduction

Build environment with the tag bmebench-a-bme-191-miccai-wavedit-distribution-aware:r1. Run run.sh with mode, suite (dev or fresh) and repetition number. The wrapper uses automatic removal, a named-container cleanup trap, no network, 3 GiB memory, two CPUs and all four requested thread variables set to two. The frozen manifest is records/r1/frozen.sha256. Run audit.py and report.py from the private authoring directory to check source anonymity, threshold agreement, replay equality, controls, timing, headroom and determinism. The task uses the original license verbatim outside the image. No external trial was submitted.
