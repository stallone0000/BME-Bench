# Role C independent audit

**ready_for_luna · 100/100 · zero defects**

## 1. Deadline repair verified

The corrected tests/check.py uses the monotonic clock only for reporting. Harbor enforces the 600 seconds specified by task.toml and CONTRACT.md. tests/test.sh initializes a zero reward before execution. I checked the simulated-clock regression in b-controls/deadline.py and deadline.log. Worker 19 remained active at seconds 575, 576 and 584 and the suite passed 20/20 at simulated second 585. The earlier rejection is resolved.

## 2. Full text and upstream integration — pass

- seed_spec.json gives 2025 and DOI 10.1088/1361-6560/add83a, consistent with the [indexed publication](https://pubmed.ncbi.nlm.nih.gov/40359963/) and repository README. The local links resolve. pdfinfo parsed an 11-page PDF. The manuscript text contains 57,837 characters and matches fresh pdftotext output byte for byte. PROVENANCE.md distinguishes the earlier manuscript and its author list from the journal publication.
- Section IV.A explicitly links the [official repository](https://github.com/yqx7150/DP-MDM). The clean checkout's origin matches the seed and HEAD equals e0e75f339a18a28b091567a19b4bd4ad9fdbd533.
- Checked the provenance mapping for II.A equations 1–2, III.C equations 10–16 and III.E Algorithm 1 against upstream SAKE.py lines 14–63 and 112–159 and sampling.py lines 70–78 and the cascade beginning around 625. The shipped physics kernels keep coil-wise normalized FFTs and Fortran-order patch lifting and folding. The adapted inverse undoes centering. SAKE.project truncates the complex SVD on the reference tile. The engine calls the weighted predictor and corrector with three windows at each of 25 levels, then phase-corrects and blends acquired samples before sensitivity decoding. The worker verifies one projection and 150 calls each to estimate, pc_mean and update.
- This is substantive multicoil MR inference on synthetic phantoms. The reference uses analytic image priors and joint shot calibration in place of missing trained checkpoints. solve.sh installs only the two supplied extension bodies. Neither body accesses tests or truth.

## 3. Anonymity and execution — pass

- All 11 public handoff hashes and four frozen verifier hashes matched. No task-root README exists. Scanning instruction.md and the full environment found no paper identifiers, authors, venue or repository URLs. Only Apache licensing URLs occur. The entire task tree was clean for the listed usernames, host, group, shared path and mirrors. The author is BME-Bench and there is no verifier.environment table.
- Docker inspection confirmed arm64 and default root for bmebench-base-imaging-gpu:arm64. The Dockerfile keeps root. The grader drops privileges for scan workers. The task explicitly uses two CPU cores and zero GPUs, so no GPU compose file is needed. The image copies local files and pins numerical threads. Fixed seeds and fresh-process replay support deterministic operation.
- Harbor allocates 4096 MiB and leaves networking at its default. The verifier monitors a stricter 3 GiB working-set limit. B reports a 109,031,424-byte cgroup peak under a 3 GiB offline cap, with zero VRAM. The offline oracle record passes 20/20. No computation depends on network access.

## 4. Harbor receipts and controls — pass

Inspected both native jobs under synth/b-verify-jobs with the task ID and oracle/nop suffixes. Both job locks specify Harbor 0.28.0. Both trials use task_checksum 756a2b25a029553f704f7ca5242fd2e6ab7fff062214e1254606de1047f9e5c9. Each job completed one trial with zero errors. No Harbor rerun was performed.

| Agent and trial suffix | reward.txt and trial reward | exception_info | Passed | Grader seconds |
|---|---:|---|---:|---:|
| oracle a5bQvs9 | 1.0 | null | 20/20 | 30.100 |
| nop cuRkk2k | 0.0 | null | 1/20 | 13.873 |

Both verifier/results.json files include three scans each for compact, oblique, periodic, impulses, navigator and variable, plus oblique1 replay and the aggregate. Only replay passed for nop.

The standalone adjoint replacement failed engine integrity for 0.0. The strong control in b-controls/make.py uses bounded navigator fitting, robust Gauss–Newton shot refinement and SENSE updates. Its raw record passes 3/20, failing scans in all six families and the aggregate for 0.0. The adaptive complex TV winner from prior-report.md dropped from 20/20 to 3/20 and 0.0 across the same six families. The separately archived author reference still passes 20/20. No numbered round archive was identified.

## 5. Ground truth and discrimination

The contract specifies a forward model and interfaces without prescribing the inverse solver. Unknown anatomy, shot shifts, coil-specific interference and missing frequencies prevent local exact-output or convex optimality certification. No microbenchmark determines quality.

1. Calibration uses row then column frequencies with negative 2π factors and positive acquisition phase. tests/scans.py averages squared unwrapped phase error over the entire grid and all nonreference shots, then combines it with squared relative complex image error before the square root.
2. Inlier re-modulates the prediction with estimated parameters and includes shot zero. It excludes individual injected coil samples and uses clean K in the denominator. Unseen selects shot −1 across all coils.
3. Air uses the complement of two default binary dilations of positive magnitude support. Detail uses the magnitude Laplacian of Gaussian with sigma 0.85, reflect boundaries and truncation 4. Both match the public definitions.

All six mean and seven per-scan ceilings match and equality passes. The byte replay uses row-major complex64 and float64. Recomputed oracle reserves from all 18 raw rows using 100 × (1 − measured / ceiling). Minimum mean reserve was 38.761% for Inlier. Minimum scan reserve was 27.097% for Peak, followed by 27.494% for Unseen. All exceed 15%.


| Reserve against ceiling | Magnitude | Detail | Unseen | Calibration | Air | Inlier | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean (%) | 54.458 | 57.175 | 45.210 | 49.847 | 42.177 | 38.761 | — |
| Worst scan (%) | 58.425 | 62.563 | 27.494 | 38.323 | 57.084 | 51.482 | 27.097 |

The staged module and prefix checks, 1 MiB file limit, silent stdout, read-only inputs, finite arrays, reference row, phase bounds and gain range follow the public interface. All six families fit the stated grid, coil and shot ranges. The navigator family exercises the inclusive parameter limits. Each scan contributes once to the mean. Replay adds no weight.
