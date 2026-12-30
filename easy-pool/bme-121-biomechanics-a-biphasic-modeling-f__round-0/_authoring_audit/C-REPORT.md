# Role C independent audit

**ready_for_luna · 96/100 · zero blocking or scoring defects**

Task `bme-121-biomechanics-a-biphasic-modeling-f`, T06_CPS, physics-robotics, round 0. All 28 public handoff hashes, six frozen test hashes and the verifier's immutable build inputs matched. No task files changed. I inspected the native receipts without launching Harbor.

## 1. Full text and official source — pass

* The three local links resolve. The seed gives 2026. The 14-page PDF parsed with pdfinfo and its title and DOI match the seed. The 55,396-character text includes the 2026 publication record, model, appendices and data availability statement. Removing line breaks and soft separators from lines 1238–1240 yields the checkout's GitHub origin, ignoring case. Clean checkout HEAD matches the seed exactly at `c5856f98806a100fda3f9341c27cb55d18b21f74`.
* PROVENANCE.md maps §§2.2.2–2.2.4, equations 11–21, to permeability and solid models, §2.3 and A3–A6 to quadrature, state layout and global residual assembly, and equations 26–28 to pressure-study outputs. The inverse acquisition and mesh-transfer experiments are explicitly synthetic. The final provenance paragraph uses older verifier filenames. The current equivalents are `tests/ref.cpp` and `tests/check.cpp`. This naming note does not affect the upstream mapping.
* I compared the supplied sources with the checkout. StateVector, DofLayout and ArteryProfileCache retain upstream implementations. GlobalResidualAssembler retains double-precision solid and fluid assembly with autodiff branches removed. Both the compiled bridge and separate trusted reconstruction use these kernels. The solver must satisfy the assembled equations even when its own convergence flag is true.

## 2. Anonymity and execution — pass

* Scanned instruction and environment for paper title, authors, journal, identifiers and repository references. No matches. No task-root README exists. The named license stays in the private solution. The whole task tree was clean for the specified accounts, host, group, shared path and mirror strings. The manifest names BME-Bench and has no verifier environment section.
* Docker inspection confirmed arm64 and default root for the seed-authorized bmebench-base-physics-robotics:arm64. No USER override, GPU or compose requirement. Two CPUs, internet disabled, local build, fixed specimen seeds, deterministic oracle and single-thread numerical libraries. Candidate execution drops privileges. No load-dependent speed metric.
* The manifest provisions 4096 MiB. The workload budget is 3 GiB with zero VRAM. The grader limits individual candidate processes to 2600 MiB address space and samples aggregate unprivileged RSS every 25 ms. Oracle peak sampled RSS was 427.64 MiB. Sampling excludes trusted processes and cannot establish an instantaneous whole-container peak. The measured workload has ample margin. The oracle took 98.65 s within 565 s verification and 600 s harness limits.

## 3. Engineering and shortcut resistance — pass

* The C++ model solves moving-radius equilibrium with anisotropic hyperelastic stresses, pre-stretch, strain-dependent filtration and pressure closure. Python fits noisy multichannel measurements, discrete coupling, registration losses and clock drift. Validation rebuilds physical states across eight pressures and two resolutions. JSON carries process inputs and outputs. Grading requires physical fields and conservation.
* The public specification defines observations and errors without prescribing a solution. The combination of nonlinear equilibrium, latent loads, missing channels, discrete choices and mesh compensation precludes simple exact-output fuzzing or a convex optimality certificate. The oracle script only installs the two submissions. Its code uses public loads and kernels, with no private test access or specimen table.
* I checked B-REPORT.md against b-controls sources and verifier files. The approximate expansion/Darcy bypass scored 0.0. The static fit and strong fit each scored 0.0 with twelve numerical specimen failures across six families. The strong control solves equilibrium, fits both modes, trims frames, jointly estimates interference and applies a linearized mesh correction. Its failures were metric failures. The role ledger confirms round 0, so no previous winning strategy applies.

## 4. Native receipts — pass

Under `synth/b-verify-jobs/`, both task-ID jobs have Docker and Harbor 0.28.0 in lock.json. Trial result.json has null exception_info and valid rewards matching verifier/reward.txt in each job.

| Job suffix | Trial suffix | Reward | Specimens passed | Means passed |
|---|---|---:|---:|---:|
| -oracle | SDr8hyb | 1.0 | 12/12 | 6/6 |
| -nop | iD9aVxy | 0.0 | 0/12 | 0/6 |

Both verifier/results.json files cover specimen IDs 0–11 in six pairs and all six mean checks. The starter exits with code 1 on every specimen, leaving means unavailable and correctly failed. Neither receipt used the one-row execution fallback.

## 5. Fairness and independent ground-truth checks — pass

I compared the public deliverables, domains, measurement units, channel ordering, acquisition bounds, validation loads, state layout, hard checks and inclusive thresholds with the bridge, bench.py, check.cpp and grade.py. Three detailed checks follow.

1. **Pressure and orientation.** check.cpp accumulates positive −q times resistance from bath to lumen, compares the midpoint divided by imposed pressure within 1e−7 and checks du/dr < 1 for increasing reference position. The final two residual entries enforce 1e−8 mm endpoints alongside the 1e−7 global bound.
2. **Solid area and stress.** Fluid fraction uses elastic volume alone. Stress uses interpolated pre-stretches and total volume. The two equal Gauss weights contribute h r (1−phi) per point after cancelling π against reference area. Relative tolerance is 1e−6.
3. **Mesh and aggregation.** bench.py samples interior nodes i and 2i, averages each pair of fine cell means before differencing and separately normalizes all three geometry quantities at 2 kPa for the last six loads. Geometry and flux use relative errors, the remaining axes absolute errors. grade.py floors each specimen denominator at 1e−12 before averaging and applies both inclusive limits.

Recomputed from the twelve oracle score vectors. Margins are 100 × (1 − statistic / public ceiling), rounded for display.

| Axis | Mean | Maximum | Mean margin | Individual margin |
|---|---:|---:|---:|---:|
| Geometry | 0.301402 | 0.446388 | 33.02% | 28.81% |
| Flux | 0.281290 | 0.424603 | 27.69% | 28.28% |
| Porosity | 0.263667 | 0.312722 | 32.74% | 47.71% |
| Pressure | 0.834076 | 0.963043 | 17.42% | 22.34% |
| Radial | 1.000448 | 1.012719 | 20.60% | 20.88% |
| Hoop | 0.919622 | 1.204926 | 25.23% | 20.20% |

All twelve margins exceed 15%. The score reserves four points for limited memory telemetry and the private filename discrepancy. Neither affects the benchmark outcome.
