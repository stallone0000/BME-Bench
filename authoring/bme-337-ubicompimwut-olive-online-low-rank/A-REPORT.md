# Round 0 engineering report

## Scope and execution

T09_BRB, CPU-only, ARM64 C++17/Eigen. Each run includes 336 closed-loop synthetic fittings, 32,256 stride decisions and approximately 3.2 million bilateral control ticks. The private source mapping is in PROVENANCE.md. The paper's teacher distillation is outside this deployment exercise. The original demonstration has EMG decay with time regardless of commanded torque. Here delayed assistance changes the ground-truth unserved moment, which changes muscle recruitment and coupled motion and thus the next observation. This simulation does not represent medical validation or measured participant outcomes.

The plant advances two damped hip deflections at 100 Hz with a coupled pelvic velocity term, first-order delayed actuator dynamics and a hidden voluntary trajectory. Adversarial conditions include timing mismatch, voluntary motion, intermittent pair artifacts, drift, and altered load or gait speed. The nominal, slow-drive, long-EMG-lag, high-artifact, fatigue, asymmetric, high-cadence, slow-loaded, stiff/noisy, compliant, compound and large-load-variation regimes all include nonstationary terrain bouts. Each fitting has a fresh wearer, variable stride lengths, changing signed load and a random terrain sequence.

The verifier compiles its physical rig against the image's engine headers and object files. It builds the learner from the supplied run.cpp and the two submitted trainer files in a fresh directory. All torque decisions pass through the trainer interface in a separate process. There is no file of predictions or trusted user-supplied score. Each returned update determines the leading columns actually used by Policy::forward. That function evaluates a factored middle layer between two rectifiers, followed by the original action projection and clamp. A tied input factor encodes signed phase pairs. This specialization replaces random base initialization and the untrained gate heads. The factorized multiply is algebraically equivalent to forming the dense residual. SensorProcessor::build_state populates the observations. RewardShaper::compute, including bilateral stability and inertial effort, directly controls the next gate. OnlineTrainer::update_history advances the EMA. Verified normalized source equality for sensor.cpp, reward.cpp and the config, matrix, sensor and reward headers after removing comments, whitespace and renaming the namespace and include paths.

## Calibration and reference

An early fixed voluntary waveform allowed a nominal mechanical inverse to tie the reference. The final plant includes voluntary first- and second-harmonic excursions, requiring separation of unserved moment from natural kinematics. The reference uses redundant EMG rejection, per-leg latency and response identification, overlap-only periodic fitting and harmonic impulse balance. It tracks terrain slopes and two shared drift states with a recursive covariance update. It compensates motor phase and attenuates high-frequency assistance while choosing the active prefix and respecting factor limits. The test rig enforces the physical ceilings on the actual commands.

Development uses seed 144709. The independent suite uses 967733, changing the full wearer, waveform, fault, loading and sequence draws. Its sole source difference is the seed in score.py. Both reruns of each suite returned exactly the same 12 vectors and pooled vector. The limit margin is 100 × (limit − observation) / limit. For each regime ceiling the observation is the maximum over the 12 regimes.

| Metric | Lock | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Effort | Pooled | 0.596 | 0.4824082 | 19.06% | 0.4796629 | 19.52% |
| Over-assistance | Pooled | 0.121 | 0.0972610 | 19.62% | 0.0999456 | 17.40% |
| Balance | Pooled | 0.0516 | 0.0413001 | 19.96% | 0.0414529 | 19.66% |
| Detail | Pooled | 0.12 | 0.0967932 | 19.34% | 0.0978778 | 18.44% |
| Curvature | Pooled | 0.0468 | 0.0378736 | 19.07% | 0.0379879 | 18.83% |
| Capacity | Pooled | 15.56 | 12.6266121 | 18.85% | 12.6489335 | 18.71% |
| Effort | Worst | 0.688 | 0.5563685 | 19.13% | 0.5481159 | 20.33% |
| Over-assistance | Worst | 0.147 | 0.1178983 | 19.80% | 0.1214029 | 17.41% |
| Balance | Worst | 0.0638 | 0.0511317 | 19.86% | 0.0515269 | 19.24% |
| Detail | Worst | 0.142 | 0.1149663 | 19.04% | 0.1141207 | 19.63% |
| Curvature | Worst | 0.059 | 0.0473502 | 19.75% | 0.0473408 | 19.76% |
| Capacity | Worst | 15.91 | 12.8898810 | 18.98% | 12.9642857 | 18.51% |

All four reference runs had zero protocol, nonfinite, rank, inactive-column, factor-norm, torque and slew violations. These are hard per-decision or per-tick checks with no permissible violations. Capacity counts the actual discrete rank on every stride.

## Discrimination

The untouched and standalone controls score identically because the verifier recompiles the trainer even if a runnable external controller already exists. The independent executable supplies load- and terrain-dependent sinusoidal assistance. The decoupled control uses a fixed two-harmonic, phase-advanced myoelectric update. The strong control uses redundant pair quality checks, a delayed ridge fit for muscle recruitment, mechanical inversion with pelvic coupling, terrain-specific exponentially weighted load regression and fast innovation correction. It identifies transport delay and motor poles from telemetry, compensates the frequency response and applies adaptive rank and norm limits. It uses nominal muscle gain and latency. It passes effort, detail, curvature and capacity in aggregate but fails over-assistance and balance. No control failed due to build errors or invalid data.

| Control | Effort | Over-assist | Balance | Detail | Curvature | Rank | Pooled misses | Failed regimes | Reward |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| nop | 2.50677914 | 0 | 0.291348649 | 0.498461808 | 2.14458333e-07 | 4 | [1, 3, 4] | 12 | 0.0 |
| standalone_bypass | 2.50677914 | 0 | 0.291348649 | 0.498461808 | 2.14458333e-07 | 4 | [1, 3, 4] | 12 | 0.0 |
| decoupled_or_static | 2.66709693 | 0.751094938 | 0.462494909 | 0.500345338 | 0.0170209306 | 8 | [1, 2, 3, 4] | 12 | 0.0 |
| strong_competent_baseline | 0.557274738 | 0.191695978 | 0.0637088064 | 0.0985862565 | 0.038989255 | 12.6750992 | [2, 3] | 12 | 0.0 |

Miss indices follow the six metric columns from 1 to 6. The strong control violates both over-assistance and balance on 6 regimes (zero-based IDs [2, 3, 4, 6, 9, 10]). Full vectors and failures per regime are in runs/. The control evidence is a proxy for difficulty. No frontier-agent trial was run.

## Docker verification

The private check script invokes the prescribed dev tag with automatic removal, two CPUs, thread limits, disabled networking, and a 3 GiB memory and swap ceiling. The image already includes Eigen. The public smoke passed. Harbor 0.28.0 parsed the task configuration successfully. Verification used manual Docker runs. The runs below execute tests/test.sh after installing the solution or a private control. Elapsed time includes both C++ builds. Memory is cgroup memory.peak. These are resource observations, never performance score terms.

| Job | Reward | Wall seconds | Peak MiB | 600 s budget / elapsed |
|---|---:|---:|---:|---:|
| devFinal1 | 1.0 | 29.961 | 472.49 | 20.0× |
| devFinal2 | 1.0 | 33.681 | 472.94 | 17.8× |
| freshFinal1 | 1.0 | 28.411 | 472.50 | 21.1× |
| freshFinal2 | 1.0 | 22.495 | 472.48 | 26.7× |
| nop | 0.0 | 22.821 | 295.37 | 26.3× |
| standalone_bypass | 0.0 | 22.773 | 295.46 | 26.3× |
| decoupled_or_static | 0.0 | 26.848 | 295.47 | 22.3× |
| strong_competent_baseline | 0.0 | 25.432 | 469.73 | 23.6× |
