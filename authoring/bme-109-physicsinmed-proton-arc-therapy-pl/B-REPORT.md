# Independent proton arc verification

**Ready for C.** Both native Harbor baselines behaved as required. All seven private controls scored zero.

## Scope and independence

The public review found no provenance or infrastructure identifiers. The authorized ARM64 physics-robotics base defaults to root. The current task configuration disables runtime networking. Before this repair the handoff matched five public files and had a stale hash for task.toml. The updated handoff covers all six files.

The original blind build kept the calibrated phantoms and limits together, replaced invocation, replay, aggregation and shell code, and extracted the protected prefix from the starter. The suite was frozen before solution inspection. The manifest and prior files are in b-controls/r3-blind. The original comparison to upstream ATOM.py confirmed the motion code with a renamed search function, additional Ruckig exception handling and comment and formatting changes.

## Role C timing repair

The public contract now specifies the 575 s shared launch and running-process checks, the 585 s Python grader timeout, and the outer 600 s Harbor limit. All five verifier files match the blind freeze manifest. No physics, workloads, scoring thresholds or timeouts changed.

The private timing_probe.py runs the real grading loop with a simulated monotonic clock and child process. After a preceding replay, launch and running checks at 574.999 s passed with final replay ending at 579 s. Launches at 575 and 575.001 s failed. Running checks at 575 and 576 s failed. A simulated timeout command exercised the actual shell wrapper, preserving success at 584.999 s and writing failure results at 585 and 585.001 s. The probe checks the wrapper arguments and fallback, without waiting for a real timeout. See timing_probe.log.

## Verification design

Each fresh Python process loads the actual workspace source and calls plan once. The parent checks the prefix, regenerates the phantom and runs its own ATOM search and Ruckig transfers. It verifies native integer lists, size, window membership, trim bounds and slew, range order and reset, grid endpoints, aperture, switch minima and minimum time. The submitted clock determines the midpoint phase. Strict depth hits contribute obstruction-weighted coverage and squared burden across all three scenarios. The minimum coverage floor and all four ratios are mandatory. Each phantom has weight 1/12 in each pooled ratio. The case ceilings are 1 and the pooled ceilings are 0.94.

The grader ignores workspace outputs and uses a temporary reply stream, process-group cleanup, a shared deadline and failure logs. CPU-only controls ran offline with two CPUs and a 3 GiB cgroup. Harbor uses the shared main container. The 50 ms process-group RSS samples can miss brief peaks or double-count shared pages. Root access limits protection against hostile system changes. The contract permits alternate search implementations. Integration is enforced at the extension and physical replay boundaries.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Verify seconds | Timeout multiple |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 12 | 0 | 0 | 73.340785 | 8.18× |
| nop | 0.0 | 0 | 12 | 0 | 1.722560 | 348.32× |

The oracle matched both archived calibration runs exactly on losses, ratios, minimum coverage and delivery times. Its lowest coverage was 6.690941 against 1. Peak sampled candidate RSS was 119.40 MiB. Headroom is one minus the observed ratio divided by the relevant ceiling.

| Axis | Worst ratio | Case headroom | Mean ratio | Pooled headroom |
|---|---:|---:|---:|---:|
| Cold | 0.79112892 | 20.887% | 0.79017271 | 15.939% |
| Hot | 0.79080634 | 20.919% | 0.78973409 | 15.986% |
| Burden | 0.79083334 | 20.917% | 0.79016959 | 15.939% |
| Excess seconds | 0.79085748 | 20.914% | 0.79000898 | 15.956% |

## Discrimination

The standalone control compiles a replacement module without the motion library. Static uses exact speeds for short low-MU windows and leaves trims at zero. Strong uses cached Ruckig transitions, dynamic programming, exact moving anatomy, worst-ratio optimization, block shifts and coordinate descent over 100 trials. Multistart repeats the archived winning 500-trial search. The compiled baseline uses eight starts, sector swaps, phase-aware warm starts and trim polishing. The previous oracle uses fixed-weight annealing. All five integrated planners completed physical replay on every case.

| Control | Pass | Fail | Reward | Mean cold | Hot | Burden | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0 | 12 | 0.0 | — | — | — | — |
| bypass | 0 | 12 | 0.0 | — | — | — | — |
| static | 0 | 12 | 0.0 | 9.720956 | 45.659078 | 0.926394 | 0.800386 |
| strong | 0 | 12 | 0.0 | 2.045510 | 2.072897 | 0.880323 | 0.989172 |
| multistart | 0 | 12 | 0.0 | 1.684083 | 1.672163 | 0.906703 | 0.965779 |
| strong_competent_baseline | 1 | 11 | 0.0 | 1.443196 | 1.441140 | 0.882824 | 0.938231 |
| previous_oracle | 0 | 12 | 0.0 | 2.371428 | 0.578744 | 0.719008 | 0.771908 |

## Mandatory regimes

Seeds follow 409367 + 113i in the order below, starting at zero. The suite varies breathing period and excursion, acceleration and jerk, exposure aperture, monitor-unit surges, distal displacement and organ motion. Phase wrap uses the predecessor of 1, exact integer depths and fully obstructed samples. Dense target reaches 192 points. Full catalogue reaches 12 sectors, 216 angles and 40 choices per sector.

| Regime | Oracle cold | Hot | Burden | Seconds | Compiled baseline violations | Previous oracle violations |
|---|---:|---:|---:|---:|---|---|
| short_cycle | 0.789899 | 0.789038 | 0.790051 | 0.790489 | cold | cold |
| long_cycle | 0.789591 | 0.790152 | 0.790590 | 0.789630 | cold + hot | cold |
| stiff_gantry | 0.790379 | 0.789043 | 0.789679 | 0.790552 | cold + hot + seconds | cold |
| agile_gantry | 0.788622 | 0.790806 | 0.790541 | 0.790857 | cold + hot | cold |
| tight_aperture | 0.790148 | 0.789096 | 0.790211 | 0.790048 | cold + hot | cold |
| workload_surge | 0.790552 | 0.789224 | 0.790833 | 0.790286 | cold + hot | cold |
| distal_shift | 0.791129 | 0.790340 | 0.789574 | 0.789719 | pass | cold |
| phase_wrap | 0.790580 | 0.789348 | 0.789810 | 0.789545 | cold + hot + burden | cold |
| organ_shadow | 0.791089 | 0.789213 | 0.790283 | 0.789250 | hot | cold |
| organ_motion | 0.789911 | 0.789666 | 0.790455 | 0.789727 | cold + hot | cold |
| dense_target | 0.789387 | 0.790180 | 0.789949 | 0.790149 | cold + hot | cold |
| full_catalogue | 0.790786 | 0.790701 | 0.790061 | 0.789854 | cold + hot | cold + hot |

## Evidence

Private scripts and outputs are in b-controls/r3-blind. The run script takes a control name. The harbor.sh script runs the native pair from the repository root and replaces those two job directories under synth/b-verify-jobs. The probe log records 12 catalogue and mechanical checks, 13 rejected malformed or physically invalid plans, strict band endpoints, partial and total obstruction, and three aggregation probes including pooled-only failure. The freeze manifest verifies the final test files from the repository root.
