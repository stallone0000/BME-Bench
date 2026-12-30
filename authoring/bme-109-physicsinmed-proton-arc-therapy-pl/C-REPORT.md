# Role C independent audit · 98/100

**ready_for_luna** · bme-109-physicsinmed-proton-arc-therapy-pl · T10_TDST · physics-robotics

No outstanding defects. The previous timing finding is closed. All six public handoff hashes and all five verifier freeze hashes match. The score reserves two points for resource measurement precision, discussed below.

## 1. Full text and official implementation

- The 2025 journal publication in seed_spec.json matches the [indexed article](https://pubmed.ncbi.nlm.nih.gov/39842099/) and DOI 10.1088/1361-6560/adad2d. The attached full text is the October 2024 preprint. Both authoring links resolve. pdfinfo parsed 22 pages of PDF 1.5 and pdftotext reproduced paper.txt byte for byte, 67,199 characters.
- Section 2.5 footnote 1 links the RaySearch ArcTrajectoryOptimizationMethod repository. The clean local checkout has the seed origin and exact HEAD ea35d5a9d4775f5baceefe634615f8900c47e798.
- PROVENANCE.md connects §2.1 and equations 1–2 to coverage and timing, §2.2 to sector selection, and §§2.4–2.5 and Table 1 to ATOM_from_RS.py and ATOM.py. The official component is the delivery engine. The phantom, moving anatomy, constrained trims and loss functions are benchmark adaptations. The separate OpenTPS selector and clinical dose optimization are outside scope.
- I compared ATOM.py with tests/motion.py and byte-compared the latter to the starter prefix. The speed lattice, centered exposures, Ruckig transfers and graph search survive the rename from atom to fastest and added RuckigError handling. The oracle builds transfer matrices with this code. Independent replay uses it for each transition and the minimum-time check. Removing the library fails the bypass control.

## 2. Engineering and resources

- The planner jointly chooses windows, integer range corrections and gantry speeds. Path timing sets respiratory phase and changes the target hits and tissue crossings in three uncertainty scenarios. Discrete choices, slew constraints and discontinuous hits preclude a simple convex certificate. Multiple feasible outputs can pass. The contract gives scoring rules without prescribing an optimizer. The smoke case checks only the interface.
- solve.sh builds search.cpp and installs extension.py at the marker. The fixed-seed search uses case data and physical transfers. No private fixture access, stored answers or test reads were found.
- Docker inspection confirms bmebench-base-physics-robotics:arm64 and default root. CPU only, two cores, no GPU compose needed. Ruckig 0.12.2 installs at image build. Runtime networking is disabled. Both archived offline runs under 3 GiB reproduced all 12 Harbor loss vectors, ratios, coverage minima and delivery times exactly. The larger cgroup peak was 157,282,304 bytes.
- Harbor provisions 4096 MiB for the whole environment. The planner budget is 3 GiB, checked by process-group RSS sampling about every 50 ms. Sampling can miss brief peaks or count shared pages twice. Harbor oracle peak sampled RSS was 119.40 MiB. The separate capped runs substantiate fit. Runtime is a budget only, with no speed-based scoring.

## 3. Anonymity

The agent-visible instruction and environment contain no paper title, authors, venue, DOI, preprint identifiers or repository URLs. No task-root README exists. The whole task tree was clean for all listed usernames, hostname, group, shared path and mirror patterns. task.toml sets author_name to BME-Bench and has no verifier.environment table.

## 4. Native Harbor receipts

I checked both jobs in synth/b-verify-jobs under the task ID with suffixes -oracle and -nop. The environment selected by B's harbor.sh reports Harbor 0.28.0. Each job completed one trial with zero errors. Trial result.json had null exception_info and agreed with verifier/reward.txt. Both verifier/results.json files contained the 12 distinct regimes in generator order and four pooled checks. No Harbor rerun was needed.

| Trial suffix | Agent | Reward | Passed | Failed | Verifier seconds |
|---|---|---:|---:|---:|---:|
| 495QFMw | oracle | 1.0 | 12 | 0 | 73.341 |
| ApjfUCJ | nop | 0.0 | 0 | 12 | 1.723 |

Nop attempted every case and failed at candidate execution. Oracle completed physical replay and passed all pooled checks. Minimum coverage was 6.690941 against 1. I recomputed margins as one minus ratio divided by ceiling.

| Axis | Worst ratio | Margin at 1 | Mean ratio | Margin at 0.94 |
|---|---:|---:|---:|---:|
| Cold | 0.791129 | 20.89% | 0.790173 | 15.94% |
| Hot | 0.790806 | 20.92% | 0.789734 | 15.99% |
| Burden | 0.790833 | 20.92% | 0.790170 | 15.94% |
| Excess seconds | 0.790857 | 20.91% | 0.790009 | 15.96% |

## 5. Independent controls and fairness

B-REPORT.md agrees with b-controls/r3-blind/runs. All seven controls earned 0.0. Standalone replacement violated the protected prefix. The 100-trial strong planner uses cached motion transitions, dynamic programming, phase-aware scoring, block shifts and coordinate descent. It reached numerical replay on all 12 and failed all 12, including short_cycle, stiff_gantry and phase_wrap. The compiled baseline passed only distal_shift. Static, the archived winning multistart strategy and previous_oracle each failed all 12 after replay. These failures establish discrimination independently of the prefix check.

I traced the public schema, units, indexing, sector order, range resets, trim slew, grid, exposure and switch conventions through invoke.py and grade.py. Three detailed checks follow.

1. **Motion.** Replay uses unwrapped index gaps times pitch, checks exposure width, allows a switch shortfall up to 1e-7 s and includes the last exposure. It compares total time to fastest within 1e-6 s and scores the submitted clock, allowing ties.
2. **Phase and crossings.** The midpoint phase uses floor then modulo eight. Both depth endpoints miss. A fully obstructed hit adds zero coverage and one burden. The floor covers every scenario and point. This matches the contract and B's boundary probes.
3. **Loss and aggregation.** Cold and hot square deviations outside the ±1 deadband. Excess time uses the minimum duration across all angles, including unselected angles. Every case ratio must be at most 1 and every equally weighted axis mean at most 0.94. A pooled-only failure earns zero.

**Timing repair verified.** CONTRACT.md now specifies the shared 575 s deadline from grader main, checked before launch and while running, including intervening replay. An observed exit permits subsequent replay. The shell applies 585 s from Python launch with 3 s cleanup grace inside Harbor's 600 s. The simulated timing log confirms acceptance at 574.999 s with replay ending at 579 s, rejection at 575 s, and wrapper failure at 585 s. This resolves the prior rejection.
