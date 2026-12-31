# Round 0 engineering report

## Scope and critical path

The task tests endoscopic forecast inference on a calibrated rotating needle bench. The private source ledger maps sections, equations and files. The clinical videos are unreleased. The simulated trajectories do not establish surgical efficacy. No learned checkpoint or training convergence is required. The target ARM64 image performed all computation on two CPUs with networking disabled and a 3 GiB cgroup limit. No GPU slot or compose override was used.

Byte comparisons against the pinned checkout matched collate.py, guidance.py, direction_map.py, ade.py, fde.py and frechet.py exactly. The evaluator is a trimmed and instrumented version of the upstream batch rollout. The fixed adapter rasterizes prefix-only confidence and invokes the upstream padded collator. Its evaluator passes observed crops, coordinates and mask to the observation encoder, calls the modified goal generator with a bank of independent demonstration traces and runs the policy autoregressively. The inherited soft compass integration and active masks determine all scored positions. The verifier holds true trajectories outside the model subprocess, checks the integration manifest, independently replays each logit/magnitude trace and evaluates the original keyframe metric functions and expert direction labels. Direct coordinate submission has no entry point. The upstream license travels with the private verifier in tests/NOTICE.

Every suite has 1152 movies. The 12 parameter rows in tests/phantom.py vary foreshortening, tissue drift, illumination, transient instruments, glints, drive modulation, load dispersion and noise. Within each row stratified random poses and oscillatory deflections cross two observation lengths and two sampling intervals. RGB rendering includes a moving texture, vessel-like strands and an antialiased metal shaft. The shaft and texture have separate reference frames. Ground truth uses continuous geometry, avoiding leakage from future spline knots.

The reference estimates the tissue frame by robust registration, initializes a conic in that frame, then fits transverse metal intensity profiles and both endpoint responses with a constrained moving projection and timing model. The demonstration bank informs radius and phase. Sparse pins and the current rollout state constrain the forecast. The action head balances directional probability calibration against tracking error and limits changes of velocity. The approach uses a model of the specified bench dynamics, without hidden trial parameters. It replaces offline neural training and retains the paper’s test-time navigation problem.

## Repeatability and resources

The early stress draw (1470914097) passed binary grading but had pooled ADE, FD and Brier margins below 15%. It was retired into calibration. The final ceilings reflect those observations, including a tighter local acceleration ceiling. A second draw (1835315853) revealed sensitivity in the worst-regime distance metrics. We doubled the regime size by pairing the two complete 48-movie panels (30741 and 1835315853) in development. The final check uses two further independent panels. Each regime has its own full set of six ceilings.

Development and independent suites ran twice each using the same image and solver. The independent seed pair was drawn after calibration. It regenerates all cases under the same regime definitions, including texture and demonstration noise. Raw full-precision JSON fields match across repeats for each seed. Timings are in-process verifier wall times, including worker startup and excluding Docker startup and initial verifier imports. Memory is the container cgroup peak, including the model and verifier.

| Log | Seed | Result | Seconds | Peak MiB | Timeout multiple |
|---|---:|---:|---:|---:|---:|
| oracle1 | [30741, 1835315853] | pass | 82.969 | 746.04 | 7.2× |
| holdout1 | [729333243, 294786138] | pass | 85.466 | 745.54 | 7.0× |
| oracle2 | [30741, 1835315853] | pass | 79.134 | 747.57 | 7.6× |
| holdout2 | [729333243, 294786138] | pass | 69.419 | 746.23 | 8.6× |

## Error budgets

Headroom is 100 × (ceiling − observed) / ceiling. The regime statistic is the largest regime mean separately for each metric. Pooled limits bind across the complete suite. The local checks prevent a trade of severe failures against easy cases.

| Check | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Pooled ADE | 0.994 | 0.803501 | 19.16% | 0.827419 | 16.76% |
| Pooled FD | 1.490 | 1.204826 | 19.14% | 1.229701 | 17.47% |
| Pooled Velocity | 0.230 | 0.184201 | 19.91% | 0.185412 | 19.39% |
| Pooled Acceleration | 0.186 | 0.150644 | 19.01% | 0.147439 | 20.73% |
| Pooled Brier | 0.220 | 0.174328 | 20.76% | 0.173398 | 21.18% |
| Worst regime ADE | 1.114 | 0.848726 | 23.81% | 0.913606 | 17.99% |
| Worst regime FD | 1.682 | 1.284385 | 23.64% | 1.364515 | 18.88% |
| Worst regime Velocity | 0.249 | 0.198868 | 20.13% | 0.204836 | 17.74% |
| Worst regime Acceleration | 0.218 | 0.177730 | 18.47% | 0.178648 | 18.05% |
| Worst regime Brier | 0.242 | 0.184759 | 23.65% | 0.187729 | 22.43% |
| Worst regime FDE | 1.540 | 1.195734 | 22.35% | 1.197623 | 22.23% |

| Hard check | Required | Dev and independent |
|---|---|---|
| Files and entry points | Both edits and every fixed digest | Pass |
| Outputs | Finite, guidance in [0,1], magnitude in [0,0.05] | Pass |
| Replay | ≤0.001 pixel/component | Pass |
| Travel and acceleration | ≤13 px/frame and ≤8 px/frame² | Pass |
| Regimes accepted | 12/12 | 12/12 |

## Wrong controls

The unchanged starter and a separate demonstration-based harmonic forecast both fail integration. The static control extrapolates the recent least-squares velocity through the compass decoder. The strong solver uses robust tissue registration, iterative trimmed ellipse initialization, joint soft-L1 fitting of shaft points, pins, projected pose, harmonic translation and rate, radius and speed priors, last-pin correction, and the same calibrated action head as the reference. Its failure is quantitative. Both numerical controls complete the full trace checks.

| Control | Reward | ADE | FD | Velocity | Acceleration | Brier | FDE | Failed regimes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | — | integration |
| standalone_bypass | 0.0 | — | — | — | — | — | — | integration |
| decoupled_or_static | 0.0 | 18.074396 | 33.258060 | 3.260164 | 0.721416 | 1.151595 | 33.255812 | 12/12 |
| strong_competent_baseline | 0.0 | 1.345415 | 1.988510 | 0.269217 | 0.167520 | 0.191535 | 1.724942 | 12/12 |

Strong solver exceeded at least two local limits in 12 regimes. Regime numbering matches the zero-based verifier output.

| Regime | Strong solver local violations |
|---|---|
| 0 | ADE, FD, Velocity |
| 1 | ADE, FD, Velocity, FDE |
| 2 | ADE, FD, Velocity, FDE |
| 3 | ADE, FD, Velocity, FDE |
| 4 | ADE, FD, Velocity |
| 5 | ADE, FD, Velocity, FDE |
| 6 | ADE, FD, Velocity, FDE |
| 7 | ADE, FD, Velocity, FDE |
| 8 | ADE, FD, Velocity, FDE |
| 9 | ADE, FD, Velocity, FDE |
| 10 | ADE, FD, Velocity, FDE |
| 11 | ADE, FD, Velocity, FDE |

Both starter and solved smoke checks passed. Harbor parsed the configuration and resolved the task locally. Tests were run with Docker, without a full Harbor agent trial. The controls provide discrimination evidence. A blind frontier-agent pass rate has not been measured. Rebuild with the specified dev tag before rerunning the private run script. Use the first argument oracle or a control directory name and optionally the comma-separated seed pair as the second argument. Full unrounded values are in the corresponding logs.
