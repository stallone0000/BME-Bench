# Role A engineering and calibration report

## System boundary

The task extends the official single-model implementation of masked multichannel EMG reconstruction. See PROVENANCE.md for the paper mapping and source pin. In the current receiver, 16 channels at 2 kHz are split into 160 channel-specific 10 ms patches per 100 ms frame. The shared projection, mask token, channel embeddings, synchronized rotary attention, padding handling, residual blocks, normalization and reconstruction head all execute. The two-block, 40,820-parameter device uses coefficients learned privately on synthetic traces with the paper's two-part loss. train.py records the fixed seeds and schedule. The public coefficient file is a flat numeric vector. Verification never trains.

The telemetry extension models delivery of some raw EMG and a separate projection of the edge reconstruction. It uses a calibrated linear superposition of five stochastic forearm drives, electrode-dependent fractional delays, movement pickup and oscillatory mains pickup. Nonstationary poles and innovations, pad counts, contact masks and independent radio gaps change the inverse problem. The clean targets exclude both pickup fields. This phantom tests algorithmic reconstruction under specified calibration. It does not establish clinical performance or reproduce the original dataset results.

## Critical execution path and independent checks

* The only entry point is Receiver.recover in the cleaned model file. Hashes protect its frozen prefix, device transfer and parameters. Unmodified source fails before inference. The scorer loads the checked prefix separately and makes the observations with it. Two workers receive only observations and calibration over pipes. They return fixed-size binary source arrays. The scorer recomputes physical outputs, companion response and all scores. Full forward and patch embedding hooks check actual device use and the work budget. This is process separation for scoring, not a security sandbox against a malicious container administrator.
* parity.py loaded identical weights into the pinned original class from a read-only mount and the cleaned device. For paired masked frames at 12, 14 and 16 channels, maximum absolute differences in outputs and input gradients were exactly zero. See results/parity.txt. audit.py checked independent NumPy convolution against both transfers, masks and analytically scaled waveform, power and activation errors on 288 frames. See results/audit.txt.
* The oracle builds the sparse delayed forward matrix, time-varying AR precision and raw likelihood. It centers at the raw conditional mean. Four stages progressively increase confidence in the companion. Each stage derives local curvature from a patch Jacobian with attention residuals held fixed. A banded Cholesky change of variables handles the resulting short-range couplings. The objective and gradient always use the full network including inter-token attention. Recomputing the metric prevents the local approximation from fixing the final solution.
* The model and oracle were fixed before the independent stress seed. Per-regime guard calibration was refined after a first stress run. We then froze all limits and drew a further independent holdout. All suites use the same 12 regimes and eight frames per regime. Every draw includes new geometry, source realizations, masks, projection and noise. Development seed 613388, stress 37216413, post-freeze holdout 52969057. The two private stress wrappers replace only the seed and adjust the temporary verifier path.

## Dual lock

Relative margins are 100 × (limit − value) / limit. Pooled quantities are arithmetic means of window scores. For the second lock, the table shows the largest regime mean after scaling the first four values by (active channels − 5)/9. This is equivalent to the public per-array limits. Each cell gives value and percentage headroom.

| Lock | Axis | Limit | Development | Stress | Post-freeze |
|---|---|---:|---:|---:|---:|
| Pool | Lost waveform | 0.07 | 0.056706 (18.99%) | 0.055111 (21.27%) | 0.054612 (21.98%) |
| Pool | Received waveform | 0.058 | 0.047267 (18.51%) | 0.047565 (17.99%) | 0.045124 (22.20%) |
| Pool | Power | 0.052 | 0.042314 (18.63%) | 0.040029 (23.02%) | 0.042096 (19.05%) |
| Pool | Activation | 0.0248 | 0.020010 (19.31%) | 0.019183 (22.65%) | 0.018986 (23.44%) |
| Pool | Companion | 0.625 | 0.500442 (19.93%) | 0.496914 (20.49%) | 0.498576 (20.23%) |
| Regime maximum | Lost waveform | 0.091 | 0.076312 (16.14%) | 0.069821 (23.27%) | 0.067559 (25.76%) |
| Regime maximum | Received waveform | 0.0765 | 0.059359 (22.41%) | 0.063530 (16.95%) | 0.054267 (29.06%) |
| Regime maximum | Power | 0.0685 | 0.057337 (16.30%) | 0.052758 (22.98%) | 0.052131 (23.90%) |
| Regime maximum | Activation | 0.033 | 0.026738 (18.98%) | 0.026895 (18.50%) | 0.023300 (29.40%) |
| Regime maximum | Companion | 0.69 | 0.564342 (18.21%) | 0.558423 (19.07%) | 0.552903 (19.87%) |

The finite shape, exact padded zeros and non-bypass checks are pass/fail. The 2 mV rail is a hard physical safeguard. Its slack is independent of the five optimization targets.

| Suite | Peak embedded windows / 256 | Peak raw RMS / 1.25 | Absolute peak mV / 2 |
|---|---:|---:|---:|
| dev | 203 (20.70%) | 0.985794 (21.14%) | 1.12798 (43.60%) |
| unseen | 203 (20.70%) | 0.993693 (20.50%) | 1.10273 (44.86%) |
| holdout | 203 (20.70%) | 1.00202 (19.84%) | 1.38198 (30.90%) |

## Controls

All controls are executable installers in a-controls. The bypass installs a separate, runnable AR smoother. The static version uses the same calibrated sparse smoother, one model response, a bank-transpose correction in missing regions and a physical reprojection. The strong baseline uses the correct joint nonlinear likelihood, the exact AR and raw conditional mean and precision, full banded whitening, autodifferentiated attention and line-searched L-BFGS with 18 history vectors and up to 240 iterations. It satisfies the interface, budget and physical guards. Both numerical controls were scored through all 96 windows.

| Control | Reward | Lost | Received | Power | Activation | Companion | Regimes failing ≥2 limits |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | — |
| standalone_bypass | 0.0 | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 0.38779985 | 0.15519140 | 0.32016998 | 0.18904634 | 45.06366509 | 12 |
| strong_competent_baseline | 0.0 | 0.08499803 | 0.07053223 | 0.06369844 | 0.02963755 | 1.66915232 | 7 |

The two unmodified-entry controls were rejected at the integration check. Strong baseline violations by regime follow.

| Regime | Missed ceilings |
|---|---|
| fatigue | Companion |
| pinch | Lost waveform, Power, Companion |
| lift | Companion |
| mains | Lost waveform, Received waveform, Power, Activation, Companion |
| sparse | Companion |
| coupled | Power, Companion |
| burst | Lost waveform, Companion |
| contacts | Lost waveform, Received waveform, Power, Activation, Companion |
| fast | Companion |
| shift | Companion |
| weak | Lost waveform, Received waveform, Power, Activation, Companion |
| coactive | Lost waveform, Received waveform, Activation, Companion |

## Docker evidence

Built bmebench-a-bme-172-ieeetbme-tinymyo-a-tiny-foundation:dev from the authorized ARM64 base. check.sh and holdout-check.sh use fresh network-disabled containers, --rm, two CPUs, a 3 GiB memory and swap ceiling, and no GPU. All repetitions invoke solution/solve.sh. Metrics, maxima and physical checks match exactly within each pair. Full precision logs and cgroup peaks are in results/. The timeout ratio uses whole Docker invocation time in seconds from results/durations, including launch and teardown.

| Run | Reward | Seconds | 600 s ratio | Cgroup peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 79 | 7.59× | 978.2 |
| dev2 | 1.0 | 83 | 7.23× | 978.6 |
| unseen1 | 1.0 | 79 | 7.59× | 978.9 |
| unseen2 | 1.0 | 77 | 7.79× | 977.6 |
| holdout1 | 1.0 | 78 | 7.69× | 978.8 |
| holdout2 | 1.0 | 66 | 9.09× | 979.7 |
