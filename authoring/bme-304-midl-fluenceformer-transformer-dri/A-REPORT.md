# Role A verification

## Decision and scope

Ready for independent review. This is a deterministic extension of the released nine-field prediction and assignment path for prostate IMRT. See PROVENANCE.md for the paper, pin and discrepancies. The seed suggested GPU. The ARM64 base provides all required CPU kernels, so no GPU reservation, network access, extra packages or compose file were needed. No B or C repair reports were present.

## System under test

The original alignment takes ground truth at inference. In this benchmark that argument is unavailable. A solver must change the in-tree recovery hook. Each three-dimensional synthetic pelvis includes a target, rectum, bladder, hips and varying density. At each of nine angles, the simulator integrates incoming radiological depth, uses a finite lateral beam spot and forms a sparse dose matrix. A hidden plan starts with patient-specific modulation and organ avoidance. Projected adjustments trade target uniformity against spill and organ exposure. The plan is scaled to unit mean target dose. Independent noisy, incomplete dose observations represent stage one. Detached beam drafts suffer permutation, polarity changes, multiplicative gain and tilt, noise, impulse errors and detector loss. The 12 joint profiles in tests/phantom.py vary offset, pelvic size, gas, bone density, organ penalty, angular jitter, modulation, dose error, impulsive corruption, sampling and draft calibration. Each has 12 anatomies. No patient data or proprietary dose engine are used. Numerical safety checks apply only to the phantom.

For every case, the frozen evaluator runs the adapted upstream encoding and batched inference in predict.py and the reduced upstream encoder, attention block and decoder in network.py. Nine nonnegative initial fields enter the inverse problem. The 23,225 weights are a flat little-endian float32 vector, fitted once with fit.py on 96 separate training phantoms starting at 33867. The small attention bottleneck is connected explicitly. Training used the upstream four-term loss with weights 1, 0.5, 0.3, 0.2. No training occurs in verification. The original correlation implementation also runs in the independent scorer. Frozen hashes are checked before dispatch. The worker receives only the CSR operator and observable arrays over a binary stream. It returns field samples to a different process that recomputes the complete dose. This separation prevents accidental label access, with no claim of privilege isolation inside a shared root container.

The reference replaces oracle assignment with robust angular association over both lateral orientations. It estimates field and calibration variables together using iteratively reweighted dose residuals, aperture-aware curvature, a nominal prior and locally eliminated gain planes. It revisits assignment as the dose fit changes, enforces positive field support and reconciles the prescription. Pixel, derivative, shape, energy, dose and target quantile errors compete. The two-lock evaluation also has a per-case maximum of two absolute dose-volume deviations. No label alignment after inference is allowed.

## Reproduction

Harbor 0.28.0 loaded the final task and validated its configuration. The starter and installed reference both passed smoke.py on aarch64. Build the environment with the exact development tag in run.sh. From this directory use ./run.sh oracle dev and ./run.sh oracle stress. Replace oracle with a control name for the development controls. The private stress verifier differs only in the starting seed. The primary suite starts at 831012. Stress starts at 340789221, disjoint from fitting, development and calibration pilots. The controls and oracle were run in disposable containers with networking disabled, two CPUs, all four requested thread limits and a 3 GiB cgroup ceiling. Each record logs the elapsed evaluation in seconds after imports and the total container memory peak from cgroup v2. The 600 s Harbor timeout includes imports. Repeated field digests cover all C-order float64 return bytes in case order.

| Run | Reward | Evaluation s | Peak MiB |
|---|---:|---:|---:|
| nop | 0.0 | 15.280 | 455.79 |
| standalone_bypass | 0.0 | 16.693 | 457.06 |
| decoupled_or_static | 0.0 | 15.244 | 458.30 |
| strong_competent_baseline | 0.0 | 29.997 | 458.01 |
| dev-1 | 1.0 | 31.215 | 459.05 |
| dev-2 | 1.0 | 29.544 | 460.10 |
| stress-1 | 1.0 | 24.708 | 458.96 |
| stress-2 | 1.0 | 28.839 | 459.21 |

dev repeated SHA-256 `5590be87d55a82dbf74f90963aeaa254d0068854d88f109854e4446d107ccf21`

stress repeated SHA-256 `79b09827f0d913ece74bb217b5d49f3ba287ad4922666fc9eeb2528b40b8a31b`

## Oracle margins

Headroom is 100 × (ceiling − measured error) / ceiling. Worst denotes the largest regime mean on that metric across all twelve profiles. Safety denotes the maximum over both end points and all cases. Limits apply to unrounded values.

| Lock | Ceiling | Dev | Dev margin | Stress | Stress margin |
|---|---:|---:|---:|---:|---:|
| Pooled Field | 0.057 | 0.04721261 | 17.17% | 0.04726254 | 17.08% |
| Pooled Gradient | 0.175 | 0.14411744 | 17.65% | 0.14553503 | 16.84% |
| Pooled Structure | 0.00192 | 0.00157367 | 18.04% | 0.00159075 | 17.15% |
| Pooled Energy | 0.0215 | 0.01760752 | 18.10% | 0.01651020 | 23.21% |
| Pooled Dose | 0.00625 | 0.00515514 | 17.52% | 0.00518709 | 17.01% |
| Pooled Target distribution | 0.00337 | 0.00277944 | 17.52% | 0.00276592 | 17.93% |
| Worst Field | 0.062 | 0.05191989 | 16.26% | 0.05067188 | 18.27% |
| Worst Gradient | 0.18 | 0.14918479 | 17.12% | 0.15127538 | 15.96% |
| Worst Structure | 0.00225 | 0.00186171 | 17.26% | 0.00182241 | 19.00% |
| Worst Energy | 0.0272 | 0.02303852 | 15.30% | 0.02112150 | 22.35% |
| Worst Dose | 0.00705 | 0.00591673 | 16.07% | 0.00556904 | 21.01% |
| Worst Target distribution | 0.00375 | 0.00308401 | 17.76% | 0.00308746 | 17.67% |
| Safety | 0.021 | 0.01666030 | 20.67% | 0.01724153 | 17.90% |

Each oracle run passed 144/144 field validity and safety checks, 12/12 regime locks and 6/6 pooled checks. No violations are allowed. Maximum absolute D95 and D2 errors were 0.01342897 and 0.01666030 on development, 0.01590042 and 0.01724153 on stress.

## Discrimination

The untouched predictor is a learned nominal estimate. The standalone control installs the complete reference as a separate module and exercises its mock interface, leaving the original inference path alone. The static control uses a two-orientation least-squares gain fit, one-to-one assignment, nominal filling, median smoothing and prescription scaling. The strong control uses a calibrated field-dependent noise model, dose and draft Huber reweighting, separate axial and lateral second differences, aperture-dependent prior variance, repeated affine gain fits for both orientations, linear assignment, iterative sparse solves and target rescaling. Its better pooled energy than the reference illustrates the competing objectives.

| Control | Field | Gradient | Structure | Energy | Dose | Target distribution | Regimes failing ≥1 | Regimes failing ≥2 | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.21714788 | 0.40072292 | 0.02364001 | 0.11684118 | 0.03101163 | 0.04452890 | 12 | 12 | 0.0 |
| standalone_bypass | 0.21714788 | 0.40072292 | 0.02364001 | 0.11684118 | 0.03101163 | 0.04452890 | 12 | 12 | 0.0 |
| decoupled_or_static | 0.17091162 | 0.32375704 | 0.01105250 | 0.10988801 | 0.02099211 | 0.01375964 | 12 | 12 | 0.0 |
| strong_competent_baseline | 0.05023215 | 0.18057634 | 0.00188740 | 0.01596634 | 0.00515473 | 0.00443931 | 12 | 7 | 0.0 |

The strong baseline fails both gradient and target distribution limits in profiles 2, 4, 5, 7, 9, 10, 12 (one-based). It fails the target distribution lock in all profiles. Exact per-regime observations are retained in the control logs. This is mechanical evidence against the tested methods. No frontier-agent trial was performed in Role A.
