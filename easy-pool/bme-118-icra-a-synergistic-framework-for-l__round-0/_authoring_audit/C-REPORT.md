# Role C independent audit

**ready_for_luna · 96/100 · zero blocking or scoring defects**

Task `bme-118-icra-a-synergistic-framework-for-l` · T09_BRB · physics-robotics

## 1. Source and execution

- The seed and official README identify ICRA 2025. The seven-page PDF parses and its full text contains 38,575 characters. The paper links to SIRGLab/WholeBodyControl_CTR, matching the checkout origin. The clean checkout HEAD matches seed SHA `9dadd176fc985b619ce66505308f44bfc6e8c7a5`.
- PROVENANCE.md maps II.B equations 1–9 to the rod integrator, shooting solvers and learned shape dynamics, II.C equations 11–12 to the bounded policy, and III–IV to closed-loop evaluation. I compared cosserat.cpp, solvers.cpp and the renamed trainedModel/wbc_models.bin byte for byte with upstream. All match.
- I traced the current verifier through grade.py and phantom.py. These supersede the earlier check.py and motion.py names in the private provenance narrative. Firmware.predict and Firmware.drive invoke the deployed shape and control networks. The parent recomputes drive and advances a loaded, three-section Cosserat boundary solve with encoder lag, cable play and gain. A candidate cannot supply the ground truth. The pipe transports live observations and actions. Performance depends on causal physical feedback.
- solve.sh installs two solution fragments. They estimate calibration and lateral loads and optimize a ten-step preview using reduced-resolution rod derivatives. No test reads, fixed answers or hidden run identifiers. The contract specifies plant behavior and scoring while leaving estimation and control design open. Local quadratic subproblems cannot certify success on the hidden nonlinear rollouts.

## 2. Anonymity and environment

- All 18 public handoff hashes and five B freeze hashes match. I scanned instruction.md and environment including coefficient bytes for title, author names, venue, publication identifiers and repository URLs. No hits. No task-root README exists. The task-wide scan found none of the listed usernames, host, group, internal path or mirror strings. task.toml names BME-Bench and has no verifier environment section.
- The Dockerfile uses the seed-authorized bmebench-base-physics-robotics:arm64. Docker inspection confirms arm64 and default root. The worker drops privileges. No GPU or Compose is needed. Compilation, model loading and evaluation use local assets. Fixed draws and single-thread numerical settings support deterministic execution.
- Harbor allocates 4096 MB in task.toml. I assessed the 3 GiB requirement by actual use and the separate capped run. The worker has a 3 GiB address-space limit. B's network-disabled 3 GiB Docker repeat logged a 78,270,464-byte cgroup peak and produced byte-identical oracle results. The Harbor allocation itself does not enforce an aggregate 3 GiB ceiling.

## 3. Native receipts and discrimination

Inspected both jobs in synth/b-verify-jobs with the task ID and suffixes below. Both lock files specify Harbor 0.28.0. Both trial result.json files have null exception_info and valid rewards. Each job completed one trial with zero errors. No Harbor rerun.

| Job | Trial suffix | reward.txt | verifier/results.json |
|---|---|---:|---|
| -oracle | vA3pBER | 1.0 | 12/12 runs plus pooled pass, 216 approach and 999 scored updates |
| -nop | qrqvs8v | 0.0 | One integration failure for unchanged cosserat.py |

Nop correctly stops before simulation under the explicit changed-source prerequisite. Full-suite evidence comes from the oracle and completed controls. I checked B-REPORT.md against b-controls/final logs, results and installation code. Standalone-bypass compiled and scored 0.0 at that same prerequisite. The prior winning strategy identified by A and B matches both A strong baseline fragments byte for byte. It fits gain and play, estimates force from noisy markers and uses two-step bounded least squares with loaded finite differences. It scored 0.0, failing all 12 runs across reversal, lag, occlusion, load step, sweep and payload, plus pooling. The retuned variant passed 10/13 and still scored 0.0. Static, crash, malformed and NaN controls also earned zero.

## 4. Fairness and ground truth

Checked the worker, plant and grader against the instruction and contract for array shapes, finite real outputs, reset, timing, SI conversions, base axes, cable signs, sensor availability, calibration, load and response ranges, preview padding, action bounds and all acceptance limits. The verifier uses a 560 s guard inside 600 s. Oracle verification took about 70.2 s. No timing metric affects scoring.

1. The worker records one advance with the current estimate and firmware output. The parent compares drive componentwise within 1e−10 mm and applies the 1e−7 mm allowance only to trim, increment and setpoint bounds.
2. Clearance projects both centers onto all 30 post-update segments with endpoint clipping and subtracts each radius. The 5.10 mm floor includes approach. Exposure uses the 6.8 mm hinge only on scored ticks.
3. At k = 18, acceleration uses the increment at k = 17. Backbone error excludes the clamp and uses pre-update truth. Tip error uses post-update truth. I recomputed each pooled RMS from per-run squared RMS weighted by scored lengths. All agree within 1e−12.

| Metric | Pooled RMS | Pooled margin | Worst run margin |
|---|---:|---:|---:|
| Backbone | 0.118777 | 23.37% | 36.99% |
| Tracking | 0.255650 | 31.28% | 48.27% |
| Speed | 0.128557 | 34.07% | 39.40% |
| Acceleration | 0.015686 | 44.38% | 45.12% |
| Exposure | 0.082564 | 30.62% | 17.17% |

Minimum gap was 6.353303 mm (24.57% reserve). Maximum tip error was 0.914431 mm (16.87% reserve). Maximum trim, rate and command fractions were 0.6750, 0.3594 and 0.5015. Every performance margin exceeds 15%. The final B suite governs the count of scored updates. A's earlier 1,013-tick figure predates the independent verifier.
