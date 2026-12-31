# Role A validation

## Scope and critical path

The task reconstructs a 30 Hz nine-coordinate needle-driver trajectory for control-field replay. The source mapping, commit and paper are in PROVENANCE.md. The fit gate passes for the independently executable action-field pipeline. The full video diffusion stack would not fit. The data are synthetic stereo and telemetry from a rigid four-part instrument with two moving jaws. These are simulation results only.

The upstream motion and line operators in action_utils.py are the actual scorer. An immutable prefix check protects geometry and field generation. The implementation must enter through the tracking extension in that same file. A separate interpreter receives optical and encoder arrays only. The verifier projects returned states, checks all physical bounds, renders predicted and target labels, and paints estimated attributes on target support. The common raster avoids rewarding a missing tip. Five competing errors measure coverage, depth, articulation, velocity and acceleration. Heavy smoothing sacrifices contact transients, localization noise contaminates second differences and telemetry slips can resemble rapid articulation.

Each suite uses 576 independent clips, 43,776 recovered poses and 8,640 evaluated frames. Each regime combines motion and sensor corruption. The table below identifies its main challenge. A 30 Hz motion stencil acts on neighbours one frame away even though rendered evaluation frames are spaced five apart. The contract pins reference frames, latency sign, endpoint handling, line ties, pixel quantization, saturation, aggregation and equality. Only a ten-frame stationary schema check is public.

## Reference and controls

The reference detects coincident encoder steps using leave-one-out residuals and covariance downdates, then estimates latency from robust image-flow agreement. Joint banded nonlinear fitting combines redescending stereo residuals, jaw-label reassignment, slip-dependent increment precision and a fourth-difference penalty. Early pilots smoothed too aggressively. Calibration retained fine motion and explicitly modeled group slips. The independent stress run uses frozen code and thresholds.

The baseline estimates lag across all seven possibilities, reassigns jaw observations and runs twelve full-clip Gauss–Newton iterations using vector Huber weights on optical residuals, componentwise Huber on encoder increments and second-difference smoothing. It solves coupled banded systems over all nine coordinates. The static control instead smooths telemetry with a local cubic filter at nominal alignment. The standalone control installs the complete reference in an external module and passes its own smoke check. Both it and the empty workspace leave the required entry point unimplemented.

## Oracle validation

Development seed 5631521. Calibration checks with 1651273253 and 1414263697 exposed uneven regime margins. All five pooled checks passed both. The worst joint cap was adjusted from 0.00525 to 0.00537 rad after the second check. A third calibration seed 260454773 yielded 24.84% worst part headroom and the cap was tightened from 0.0181 to 0.01785. The tracker remained fixed for all seeds. Final held-out seed 3034282676 was drawn after calibration. No per-seed solver changes. Headroom is 100 × (ceiling − error) / ceiling. Worst denotes the maximum regime mean on each axis. Repeated logs match at all eight printed decimals.

| Lock | Error | Ceiling | Dev | Margin | Held out | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Part | 0.0143 | 0.01164208 | 18.59% | 0.01194679 | 16.46% |
| Pooled | Depth | 0.108 | 0.08823269 | 18.30% | 0.08650942 | 19.90% |
| Pooled | Joint | 0.00426 | 0.00346229 | 18.73% | 0.00348508 | 18.19% |
| Pooled | Velocity | 0.00449 | 0.00366021 | 18.48% | 0.00366289 | 18.42% |
| Pooled | Acceleration | 0.00261 | 0.00212784 | 18.47% | 0.00214573 | 17.79% |
| Worst | Part | 0.01785 | 0.01452280 | 18.64% | 0.01449422 | 18.80% |
| Worst | Depth | 0.133 | 0.11137983 | 16.26% | 0.10510596 | 20.97% |
| Worst | Joint | 0.00537 | 0.00415095 | 22.70% | 0.00439288 | 18.20% |
| Worst | Velocity | 0.00595 | 0.00487775 | 18.02% | 0.00466825 | 21.54% |
| Worst | Acceleration | 0.00328 | 0.00268502 | 18.14% | 0.00255788 | 22.02% |

All four runs meet the discrete gates. Every result has the required shape and dtype, all rows are finite and within position, rotation and joint bounds. No averaging applies to these gates.

| Run | Reward | Verifier seconds | Peak cgroup MiB | 600 s / elapsed |
|---|---:|---:|---:|---:|
| final1 | 1.0 | 103.702 | 123.90 | 5.8× |
| final2 | 1.0 | 70.307 | 123.67 | 8.5× |
| blind1 | 1.0 | 81.444 | 123.66 | 7.4× |
| blind2 | 1.0 | 76.074 | 123.42 | 7.9× |
| nop | 0.0 | 4.723 | 118.33 | 127.0× |
| standalone_bypass | 0.0 | 3.444 | 118.70 | 174.2× |
| decoupled_or_static | 0.0 | 32.834 | 148.12 | 18.3× |
| strong_competent_baseline | 0.0 | 54.676 | 123.11 | 11.0× |

## Control discrimination

| Control | Part | Depth | Joint | Velocity | Acceleration | Pooled failures | Failed regimes |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | — | — | — | — | — | Entry point | Before scoring |
| standalone_bypass | — | — | — | — | — | Entry point | Before scoring |
| decoupled_or_static | 0.41663542 | 1.60779113 | 0.04851250 | 0.03050797 | 0.01343554 | 5/5 | 12/12 |
| strong_competent_baseline | 0.01953223 | 0.13443026 | 0.00744802 | 0.00522753 | 0.00583243 | 5/5 | 12/12 |

| Regime | Strong baseline exceeded |
|---|---|
| Lateral transport | Joint, Acceleration |
| Axial excursion | Depth, Joint, Acceleration |
| Wrist roll | Part, Joint, Acceleration |
| Rapid grasp | Part, Joint, Acceleration |
| Poor localization | Part, Depth, Joint, Acceleration |
| Sparse landmarks | Acceleration |
| False detections | Part, Depth, Joint, Acceleration |
| Optical blackout | Part, Joint, Acceleration |
| Encoder drift | Part, Depth, Joint, Velocity, Acceleration |
| Repeated slips | Part, Joint, Acceleration |
| Jaw exchanges | Part, Joint, Acceleration |
| Narrow stereo baseline | Part, Depth, Joint, Acceleration |

## Reproduction

Build environment/ as bmebench-a-bme-255-neurips-from-articulated-kinematic:dev. From this private directory use `./run.sh oracle`, `./stress.sh` and `./run.sh CONTROL` with the four names above. The stress wrapper changes only the seed in a temporary test directory. Raw rewards, metrics and cgroup peaks are in results/. Timing is diagnostic only. All checks used the authorized ARM64 base offline with two CPUs, four thread settings at two, a 3 GiB limit and zero GPU allocation. Harbor 0.28.0 parsed the task. The runs used Docker directly. No live frontier-agent trial or clinical validation was performed.
