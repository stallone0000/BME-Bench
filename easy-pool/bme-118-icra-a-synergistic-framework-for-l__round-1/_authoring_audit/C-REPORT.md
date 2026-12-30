# Role C independent audit · Round 1 after B1

**ready_for_luna — 98/100.** No outstanding acceptance defects. The repaired verifier records unchanged sources as an integration failure and continues through all simulations for a runnable starter. The new native nop evidence resolves the previous rejection.

## 1. Paper, repository and execution

- The seed identifies ICRA 2025. The local PDF parses as PDF 1.5 with seven pages. Its extracted title and authors agree with the 38,575-character paper.txt. The paper links to SIRGLab/WholeBodyControl_CTR and the repository links back to arXiv 2501.03859. The clean checkout has the seed origin and exact HEAD 9dadd176fc985b619ce66505308f44bfc6e8c7a5.
- PROVENANCE.md maps II.B equations 1–9 to the rod dynamics, boundary shooting and shape network, II.C equations 11–12 to the policy in wbc/control_node.py and cpp/src/nn.cpp, and III–IV to scripts/evaluate_control.py. The private Round 1 note calls the plant phantom.py. The active implementation is tests/plant.py. Both cosserat.cpp and solvers.cpp and the renamed trainedModel/wbc_models.bin match upstream byte for byte.
- All five B freeze hashes and all 12 protected rig hashes match. The verifier rebuilds C++ and uses wbc_solve_batch → solve_one → Newton shooting with LM fallback for calibration and loaded poses. The parent evaluates the exported shape network and independently recomputes the embedded policy from the reported backbone. Each action changes cable play, guide relaxation, encoder state and the following physical solve. Two moving spheres accumulate heat and exposure from shaft distances. These are simulated phantom extensions with no clinical interpretation.
- Pipes transfer observations and actions. Scoring depends on evolving physical state under partial sensing. The contract supplies the model and limits while leaving calibration, estimation and planning open. Neither exact-output matching nor a local optimization certificate establishes performance. solve.sh installs the two hooks from /solution. The oracle estimates load and extrapolates a six-step plan from available history. No test reads, future fixtures or score manipulation found.

## 2. Anonymity and operating limits

- Scanned the task tree including coefficient bytes for the named accounts, host, group, shared path and mirror strings. No matches. Public instructions, environment sources, license and assets contain no identified title, author, venue, publication ID or repository URL. No root README is present. task.toml uses BME-Bench and omits verifier.environment.
- The authorized physics-robotics base image inspected as arm64 with default root. The Dockerfile compiles locally. No GPU or compose file is needed. The isolated worker drops privileges, uses two CPUs, single-thread math and a 3 GiB address-space limit. Fixed seeds and a 560 s guard inside 600 s apply without timing scores.
- I assessed 3 GiB as actual combined usage. task.toml allocates 4096 MB to the environment. The network-disabled Docker repeat capped at 3 GiB peaked at 120,799,232 bytes for oracle and 120,836,096 for nop. Both result files matched native output byte for byte. Periodic worker RSS checks alone cannot guarantee a container-wide cap.

## 3. Native receipts and controls

Inspected both jobs under synth/b-verify-jobs using the task ID with the oracle and nop suffixes. Both lock files identify Harbor 0.28.0. Trial result.json rewards agree with verifier/reward.txt and both exception_info fields are null. No Harbor rerun was needed.

| Agent | Trial suffix | Reward | Passed / total | Scored ticks |
|---|---|---:|---:|---:|
| oracle | 2PhCQeW | 1.0 | 14/14 | 984 |
| nop | bvpsJwh | 0.0 | 0/14 | 984 |

Both verifier/results.json files contain integration, two complete runs per family and pooled scoring. I reconstructed all six pooled RMS values for each agent from squared run RMS weighted by 60, 82, 74, 90, 100 and 86 ticks twice. All agree within 1e−10. Nop tracking was 30.238963 mm against 0.385 mm.

Checked B-REPORT.md against b-controls/qualified logs, results and control implementations.

- Standalone bypass earned 0.0 with both hooks unchanged and 14 failed checks.
- The two-step controller fits play and gain, estimates load, propagates guide and heat state and solves bounded linearized updates with smoothness penalties. It passed nine checks but earned 0.0. Slow servo, reversal, blind arc and cross sweep failed, as did pooling. Peak tip error reached 2.204 mm against 1.06 mm.
- The archived Round 0 winner earned 0.0 with integration passing and all six families and pooling failing.

## 4. Contract and ground truth

1. **Physical transition.** Calibration bypasses guides and clips zero to each play interval. Live routing uses updated relaxation, the stated signs of both rotated cable terms and the extension coupling. The solver converts mm to metres and back. The worker checks finite arrays, exact shapes and one advance call. The parent checks drive within 1e−10 and all three actuator inequalities with 1e−7 mm tolerance.
2. **Clearance and exposure.** Projection clamps to both endpoints of all 30 post-update segments. The plant subtracts radius, updates temperature from geometric gap, accumulates excess dose per sphere and subtracts 0.035 times updated dose. The 4 mm floor and 78 ceiling include approach with no reset.
3. **Scoring boundary.** Starting at k = 18, body error uses pre-update nodes 1–30. Tracking and the normalized 25-to-30 chord use the resulting pose. The squared aiming multiplier is 900. First scored acceleration uses the final approach increment. All run and pooled limits agree with the contract.

| Metric | Oracle pooled | Pooled headroom | Worst run headroom |
|---|---:|---:|---:|
| Backbone | 0.109507 | 29.35% | 25.38% |
| Tracking | 0.255594 | 33.61% | 32.92% |
| Speed | 0.152992 | 40.47% | 34.82% |
| Acceleration | 0.035162 | 28.24% | 24.65% |
| Temperature RMS | 0.670526 | 26.72% | 25.55% |
| Aiming | 0.385094 | 52.46% | 54.84% |

Headroom uses one minus observed/ceiling, or observed/floor minus one for clearance. Peak tip error was 0.796523 mm, maximum dose 36.379786 and minimum buffered gap 6.390904 mm. Maximum trim, increment and command ratios were 0.833333, 0.712874 and 0.840000. The smallest reserve was 16.0% on command magnitude, above the required 15%.
