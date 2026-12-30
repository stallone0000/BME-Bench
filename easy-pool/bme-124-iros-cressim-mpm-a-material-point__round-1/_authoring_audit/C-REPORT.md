# Role C independent audit · Round 2

**ready_for_luna · 100/100 · No defects.** All five gates pass at 20 points each.

## 1. Paper and official source — 20/20

The seed gives 2025. The local links resolve. The eight-page PDF parses as PDF 1.5 and its fresh pdftotext output matches all 41,431 characters of paper.txt byte for byte. The 2025 paper names yafei-ou/CRESSim-MPM as its source. The clean checkout has the matching origin and exact seed HEAD 09aa5009b8580351f516b6df7660e87821fc5eb6.

I checked PROVENANCE.md against III.B, Algorithm 1 and equations 10–12, and IV.C, equation 19. The scatter and gather loops in src/solver/mls_mpm_algorithm.h survive in core/transfer.h, including quadratic weights, fused stress and momentum, and the velocity outer product. The extraction corrects the affine scale to 4/h². The finite arc and strand geometry from include/geometry_utils/sdf.h and rigid reaction accumulation from src/solver/mpm_rigid_contact.h feed engine.cpp and operators.cpp. The provenance distinguishes the additional clutch, relaxation and sensor model from the paper's experiments.

## 2. Authentic computation and resources — 20/20

The static CPU executable moves 512 material points through a 16³ grid, resolves both tools on shared nodes, advances payout and deformation, and returns wrench and marker histories. Both parameter estimation and replay execute this engine. The whitespace driver transports experiments. The hidden observer checks mechanics even during fitting.

The Dockerfile inherits root from bmebench-base-physics-robotics:arm64. No GPU or GPU compose file is required. The build uses local headers and disables floating-point contraction. The fixed panel and single-threaded solution require no network or random draws. B's offline controls used two CPUs and a 3 GiB limit. I assessed the 3 GiB criterion against actual use. The task allocation is 4096 MiB, while b-controls/round2/peak records 636,329,984 bytes for the native oracle and no VRAM is used. The verifier caps build address space at 3072 MiB and each invocation at 768 MiB.

## 3. Anonymity and integrity — 20/20

I scanned instruction.md and the entire environment for the title, authors, venue, identifiers and repository links. There is no task-root README. No matches appeared for the prohibited identities, host, group, paths or mirrors across the task tree. task.toml sets author_name to BME-Bench and has no verifier.environment table. The public handoff, fixed workspace hashes, four solution hashes and B's 16 frozen verifier files match. solve.sh installs only the two operator extensions and identify.cpp. The solution has no test access or stored answers.

## 4. Fairness and ground truth — 20/20

The public contract specifies units, axes, matrix ordering, parameter boxes, input and output shapes, acquisition faults, physical limits, process limits and inclusive scoring gates. It gives the physical laws and leaves the coupled solver and inverse estimator to the participant. The paired noisy acquisitions, wrapped velocities, switching filter and unseen maneuver require more than a local optimality check. No runtime ranking is used.

Three checks against tests/observer.cpp and tests/grade.py follow.

1. The observer reconstructs the opposite site reactions and signed attachment moments before testing final relative velocities. The squared residual cap 4e-8 equals (0.0002)². The release work δ(85 + 120a + 60δ) expands to the contract's yield and hardening terms. The tensile and total energy caps are both 0.0002 in their respective units.
2. All 12 midpoint and truth arrays have 2 + 87n + 6144 components, including both tensions, payout and every final position and gradient. The midpoint denominator is 0.0003 + 0.00002 times absolute target. All oracle midpoint discrepancies were zero.
3. Replay wraps the schedules while retaining filter state. Raw and exposed reaction entries are combined, markers stay raw, and indices 3, 7 and 11 of each final 12-vector remove the identity from F. Euclidean norm ratios equal the specified relative RMS. Testing both specimens at each ceiling enforces the duration maximum.

I matched all 78 recorded metric limits to the 42 published ceilings and recomputed the six pooled means. Minimum headroom was 17.745% for pooled tissue error, 0.01423017423 against 0.0173.

## 5. Native receipts and controls — 20/20

I read both task-specific jobs under synth/b-verify-jobs. Both job locks identify Harbor 0.28.0. Trial locks use Docker. Each trial result has null exception_info, valid reward and agreement with verifier/reward.txt. Both verifier/results.json files contain the build, 16 checks for each of 36, 44, 53, 62, 71 and 80 frames, and six pooled checks. No Harbor rerun was needed.

| Trial suffix | Reward | Passed | Failed |
|---|---:|---:|---:|
| Oracle NCiZqrg | 1.0 | 103 | 0 |
| Nop GdWiav9 | 0.0 | 1 | 102 |

I checked B-REPORT.md against b-controls/round2/*-log results and rewards. The standalone unloaded bypass passed only the build. The strong baseline combines bandwidth beam search, robust nonlinear reaction fitting and wrapped optical refinement. It passed 47/103 and failed 11, 12, 9, 3, 9 and 6 checks respectively across the six durations plus all six pooled gates. The archived winning beam strategy, prior oracle and static control each passed 25/103 and failed every duration. Each control earned 0.0.
