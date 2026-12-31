# Round 0 engineering report

## Scope and fit

This task targets biventricular motion phenotyping in T06_CPS. The seed requested GPU by default. The CPU exception applies because the authorized ARM64 physics-robotics base runs this small system within the memory and runtime targets without requesting a device. No extra package installation, public weights, private records or downloads are involved. No repair reports were present at intake.

The real source supplies the heart-rate-conditioned normalized phase, interpolating neural vector field, spiral neighborhood convolution, mesh reconstruction errors and longitudinal arc measurement. See PROVENANCE.md for the equation map. Seven definitions pass AST equality against the read-only checkout. In a separate Docker trace on one examination, check_path.py observed one batched PhaseWarpModule.forward, 512 ODEFunc.forward calls (two beats at 128 steps with two stages), one SpiralConv.forward, one reconstruction_metric_sums, two second_difference and two _polyline_length_bvtc calls. The accepted oracle also passed the public smoke.

The task replaces the trained variational posterior with an inference extension in the same modules.py and uses calibrated reduced-order response channels. The hidden truth and every submitted reconstruction use the same graph and temporal response arrays. The verifier hashes the source prefix, graph and metric code and imports trusted copies without the submission extension. It passes measured arrays to a separate unprivileged Python process and accepts only a bounded pair of floating arrays through its driver. Neither vertex predictions nor precomputed scores are accepted. A solution outside PosteriorEncoder leaves the entry point unimplemented. The Docker user remains root. Verification runs in main and initializes the reward to zero.

## Biomedical inference and controls

Each suite covers 360 independent beats with 148 endocardial vertices, 288 oriented triangles, 11–15 irregularly observed frames and 32 evaluation phases. The 12 cohorts in order emphasize bradycardia with delayed filling, tachycardia with RV deficit, trigger distortion, high drift with LV deficit, noisy contour bias, missing sectors with RV dysfunction, focal tracking errors with slow filling, rotation, short biventricular dysfunction scans, rapid beats with delayed recovery, clock distortion with RV deficit and mixed LV drift. Surface orientation, volume, EF and clock-centering gates hold case by case. Vertex agreement alone can hide angular and volume errors. Timing errors alter both acceleration and strain, while common pose can resemble long-axis motion. The fully synthetic anatomy and timing model do not establish clinical validity.

The reference solves for 48 motion coefficients and 84 local parameters. Its local blocks share motion but maintain independent clock and pose variables. It linearizes around the current warped samples, applies a scale prior, constrains the clock origin, downweights gross failures with decreasing capture width, and eliminates per-contour radial offsets by a rank-one correction to the weighted normal equations. The 1st and 2nd harmonic control uses the same motion and clock derivatives, both timing variables, regularized pose, 14 iterations of continuation vector Huber IRLS and an additional smooth pose harmonic. The more accurate single-harmonic variant restricts pose to the true fundamental. Both jointly fit both chambers. They treat residual contour bias as noise and keep bounded influence from large errors, which allows coherent slice shifts to bias recovered timing and acceleration. The static control fits all response and spatial coefficients with regularized least squares using nominal times. The standalone control actually executes this estimator on the smoke input and passes its shape checks before failing the required integration.

All controls are in a-controls. run.sh records the exact Docker flags, test setup and seed override for each private replication. Logs contain the unrounded matrices. The pilot showed the fundamental Huber control close to viable, prompting the addition of abrupt slice-wide misregistration before final calibration. No timing threshold depends on relative machine load.

## Measurement checks

The separate metric_audit.py probe verified opposing oriented edges and Euler characteristic two on each endocardial component. The 70 bpm nominal model gave LV/RV ED volumes of 135.62/123.12 mL and ejection fractions of 0.538/0.498. Self-comparison errors were zero except for 3.31e−7 degrees or less of normal-angle roundoff. A collapsed RV and a common nonzero clock bias were rejected. Equal and opposite offsets of 0.002 beats produced a timing error of 2.0 with a valid mean. Raw observations are in metric_audit.log.

## Repeated container runs

The development and calibration-check cohorts informed the limits. The first calibration check cleared binary grading but had under 15% margin on three worst-regime errors. Limits were revised before the third, independent blind seed was run. The motion estimator did not change between these cohorts. Each pair below has equal JSON metrics including all 72 regime errors. Peak is the whole-container cgroup memory. The command uses a 3 GiB cap and no GPU. The task parser in Harbor 0.28.0 accepted the configuration.

| Suite | Seed | Logs | Rewards | Seconds | Peak MiB | Minimum timeout factor | Invalid subjects |
|---|---:|---|---|---|---|---:|---|
| Dev | 35719 | dev2, dev3 | 1.0, 1.0 | 61.25, 60.47 | 598.92, 599.21 | 9.80× | 0, 0 |
| Calibration check | 90134077 | fresh2, fresh3 | 1.0, 1.0 | 41.37, 25.37 | 598.64, 598.40 | 14.50× | 0, 0 |
| Blind | 55381064 | blind1, blind2 | 1.0, 1.0 | 73.13, 67.60 | 598.02, 598.77 | 8.20× | 0, 0 |

## Continuous and hard gates

Headroom is 100 × (limit − error) / limit. Worst is the maximum of the 12 regime means separately in each column. Display values are rounded. The verifier uses full precision.

| Suite and statistic | Position | Normal | Acceleration | Volume | Strain | Timing |
|---|---:|---:|---:|---:|---:|---:|
| Limit pooled | 0.18 | 0.369 | 0.0258 | 0.814 | 0.214 | 9.3 |
| Dev pooled | 0.14392591 | 0.29696519 | 0.020754198 | 0.65841719 | 0.16907599 | 7.5271742 |
| Dev headroom | 20.041% | 19.522% | 19.557% | 19.113% | 20.993% | 19.063% |
| Calibration check pooled | 0.14639476 | 0.29868545 | 0.021051164 | 0.64292339 | 0.17659511 | 7.3608895 |
| Calibration check headroom | 18.670% | 19.055% | 18.406% | 21.017% | 17.479% | 20.851% |
| Blind pooled | 0.14197521 | 0.30132546 | 0.021007948 | 0.65593155 | 0.1684349 | 7.3997104 |
| Blind headroom | 21.125% | 18.340% | 18.574% | 19.419% | 21.292% | 20.433% |
| Limit worst | 0.221 | 0.438 | 0.0313 | 0.98 | 0.268 | 12 |
| Dev worst | 0.17087715 | 0.35734846 | 0.023791175 | 0.7945079 | 0.21221264 | 9.8768762 |
| Dev headroom | 22.680% | 18.414% | 23.990% | 18.928% | 20.816% | 17.693% |
| Calibration check worst | 0.18688439 | 0.3587798 | 0.026561167 | 0.8080594 | 0.226368 | 9.5773627 |
| Calibration check headroom | 15.437% | 18.087% | 15.140% | 17.545% | 15.534% | 20.189% |
| Blind worst | 0.17928894 | 0.36417051 | 0.023899092 | 0.8290119 | 0.21536568 | 10.058204 |
| Blind headroom | 18.874% | 16.856% | 23.645% | 15.407% | 19.640% | 16.182% |

The discrete requirements permit zero failures. Each run passed all 360 interface/finite checks, all 360 clock bounds and centering checks, both cavity EF and volume checks per subject, every orientation test and all frozen-source checks. Each run passed 6 pooled and 72 per-regime comparisons.

## Negative controls on development

The two integration failures terminate before quantitative scoring. The remaining controls produce finite model outputs. Counts include all regimes exceeding any local ceiling and the subset exceeding two or more.

| Control | Reward | Invalid cases | Pooled failures | Local failures | Local multi-axis | Failure |
|---|---:|---:|---:|---:|---:|---|
| nop | 0.0 | — | — | — | — | starter forward reached |
| standalone_bypass | 0.0 | — | — | — | — | starter forward reached |
| decoupled_or_static | 0.0 | 0 | 6/6 | 12/12 | 12/12 | quantitative |
| robust_joint | 0.0 | 0 | 6/6 | 9/12 | 9/12 | quantitative |
| strong_competent_baseline | 0.0 | 0 | 6/6 | 12/12 | 12/12 | quantitative |

| Pooled control errors | Position | Normal | Acceleration | Volume | Strain | Timing |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.72178806 | 1.5717876 | 0.09596699 | 2.1769693 | 0.85770678 | 25.951525 |
| robust_joint | 0.23267389 | 0.37715375 | 0.031580113 | 0.81814978 | 0.28813083 | 11.410413 |
| strong_competent_baseline | 0.34684887 | 0.40565697 | 0.045432879 | 0.98286836 | 0.45796735 | 12.841294 |

Local axis failure counts by regime, in the order described above.

* decoupled_or_static — 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6
* robust_joint — 0, 2, 2, 0, 3, 3, 0, 2, 4, 5, 4, 2
* strong_competent_baseline — 3, 4, 3, 3, 4, 5, 4, 4, 5, 6, 5, 4

## Handoff

The file manifest is in PUBLIC-HANDOFF.md. No real frontier-agent attempt was run. These are mechanical discrimination and reproducibility results, with no guarantee about the performance of a particular future agent.
