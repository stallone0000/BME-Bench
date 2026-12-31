# Role A • Round 1

## What changed

This is one CPU scanner integration task in the imaging-gpu stack. Both the recovered winning solution and the starter still have the same two output shapes. The worker supplies no acquired k-space, ground truth or regime index. The interface smoke test uses one noiseless case with neutral drift and identity covariance. The public contract describes what reaches the scanner, the statistical nuisance variables, physical bounds, scoring and execution limits. All private tests, control code and evidence are outside the public build context.

I read the full Round 0 B report before editing. Round 1 retains the upstream-derived geometry, batched local kernel multiplication and complex CG code, as well as the previously reviewed verifier structure. The nominal source/target response in the calibration dataset is the reference for the drifted local operator. See PROVENANCE.md for the checked commit, implementation mapping and the distinction between the source and synthetic extensions. The phantom scanner has no clinical validation.

* The bipolar navigator has relaxation, wrapping, abrupt changes, shot-dependent phase ramps, missing patches and individual echo outliers. A minority of observed locations have a full echo train. The remaining locations have just two observations of opposite polarity, so fitting separate intercepts independently at each pixel loses their slope information.
* A separate complex pilot contains a free magnetization at every observed site, unknown channel gain and phase, and sporadic high-amplitude receiver contamination. Imaging sees the same electronic response. The common-mode log constraint removes the unresolved complex scale. The field and response estimates must be useful for one bank that acts on withheld data.
* Digitizer noise has two shared modes plus independent noise. The verifier combines repeated taps before propagating the full covariance. High amplification can violate both the per-sample stability test and population noise budget. Shrinkage trades that risk against weak-feature loss and complex bias. The field, multicoil, reconstructed image and gradient errors measure different stages of this trade-off.
* Six acquisition families each have 14 scans. Respiratory motion has strong periodic field wander. Reposition has abrupt changes with substantial electronic drift. Susceptibility combines local lobes with holes. LateEcho increases phase accumulation and navigator corruption. Coupling combines sharper profiles with substantial off-diagonal noise and pilot impulses. Intermittent combines missing patches, large jumps and outliers. Each family varies anatomy, timing, pose and sampling. Each axis has both an independent pooled limit and an upper bound for every family.

## Reference calibration and calibration history

The reference estimates a coarse field from same-polarity coherence, then jointly updates the spatial field and an odd-echo phase ramp using robust circular fits. It alternates channel response and site magnetization estimation with leverage-aware impulse rejection. The one-time complex bank uses the corrected nominal responses, a coherent scout prediction, frequency-dependent shrinkage, and the measured channel covariance. It has no seed access, regime lookup or hidden input. The implementation uses one BLAS thread internally within the two-thread allowance.

Initial full-train pilots let a strong parity-separated estimator approach the reference. Adding accelerated partial trains created a physical need for spatial information sharing. A preliminary 60-scan validation at base 39415602 passed but missed the requested margin band on some family scores. I retired that seed to development, increased replication and froze the 84-scan design. The final fresh run changes only the seed constant in a temporary grader copy. Headroom is 100 × (1 − error / limit) evaluated before presentation rounding. Physical safety caps, type checks and execution budgets are separate from the 35 continuous performance comparisons.

## Frozen measurements

The development base is 765381 and the independent fresh base is 89273005. Each base covers six groups of 14 disjoint seeds. Each rerun used a new container. All per-scan and aggregate numerical checks matched between runs at each base. The worker also passed the first-scan replay at the end of every oracle run.

| Run | Checks | Reward | Elapsed s | 540 s margin | Peak sum MiB | Min headroom | Max headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle_dev | 123 | 1.0 | 25.187 | 21.44× | 652.82 | 16.25% | 21.73% |
| oracle_dev2 | 123 | 1.0 | 40.403 | 13.37× | 655.55 | 16.25% | 21.73% |
| oracle_fresh | 123 | 1.0 | 36.57 | 14.77× | 650.77 | 15.45% | 23.11% |
| oracle_fresh2 | 123 | 1.0 | 39.744 | 13.59× | 653.49 | 15.45% | 23.11% |

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | field | 0.586 | 0.488884 | 16.57% | 0.477791 | 18.47% |
| Pooled | multicoil | 0.0895 | 0.074640 | 16.60% | 0.073940 | 17.39% |
| Pooled | image | 0.0725 | 0.060467 | 16.60% | 0.059348 | 18.14% |
| Pooled | detail | 0.103 | 0.085389 | 17.10% | 0.084389 | 18.07% |
| Pooled | noise_gain | 0.742 | 0.600033 | 19.13% | 0.608017 | 18.06% |
| Respiratory | field | 0.59 | 0.481043 | 18.47% | 0.469320 | 20.45% |
| Respiratory | multicoil | 0.087 | 0.070686 | 18.75% | 0.069532 | 20.08% |
| Respiratory | image | 0.071 | 0.056915 | 19.84% | 0.056583 | 20.31% |
| Respiratory | detail | 0.1 | 0.080393 | 19.61% | 0.079968 | 20.03% |
| Respiratory | noise_gain | 0.78 | 0.617175 | 20.88% | 0.645641 | 17.23% |
| Reposition | field | 0.609 | 0.499548 | 17.97% | 0.483659 | 20.58% |
| Reposition | multicoil | 0.0865 | 0.070561 | 18.43% | 0.069898 | 19.19% |
| Reposition | image | 0.0705 | 0.058443 | 17.10% | 0.056622 | 19.69% |
| Reposition | detail | 0.102 | 0.082693 | 18.93% | 0.079838 | 21.73% |
| Reposition | noise_gain | 0.733 | 0.587865 | 19.80% | 0.575974 | 21.42% |
| Susceptibility | field | 0.589 | 0.480653 | 18.40% | 0.460659 | 21.79% |
| Susceptibility | multicoil | 0.085 | 0.069914 | 17.75% | 0.066021 | 22.33% |
| Susceptibility | image | 0.069 | 0.056348 | 18.34% | 0.053633 | 22.27% |
| Susceptibility | detail | 0.102 | 0.083696 | 17.95% | 0.082144 | 19.47% |
| Susceptibility | noise_gain | 0.845 | 0.683477 | 19.12% | 0.696013 | 17.63% |
| LateEcho | field | 0.55 | 0.444173 | 19.24% | 0.439025 | 20.18% |
| LateEcho | multicoil | 0.104 | 0.085896 | 17.41% | 0.084790 | 18.47% |
| LateEcho | image | 0.084 | 0.070348 | 16.25% | 0.068190 | 18.82% |
| LateEcho | detail | 0.116 | 0.095204 | 17.93% | 0.093192 | 19.66% |
| LateEcho | noise_gain | 0.8 | 0.626191 | 21.73% | 0.640325 | 19.96% |
| Coupling | field | 0.57 | 0.461095 | 19.11% | 0.452009 | 20.70% |
| Coupling | multicoil | 0.083 | 0.066779 | 19.54% | 0.068558 | 17.40% |
| Coupling | image | 0.065 | 0.052505 | 19.22% | 0.053415 | 17.82% |
| Coupling | detail | 0.094 | 0.074494 | 20.75% | 0.077690 | 17.35% |
| Coupling | noise_gain | 0.58 | 0.463490 | 20.09% | 0.490381 | 15.45% |
| Intermittent | field | 0.7 | 0.566794 | 19.03% | 0.562070 | 19.70% |
| Intermittent | multicoil | 0.105 | 0.084002 | 20.00% | 0.084838 | 19.20% |
| Intermittent | image | 0.085 | 0.068243 | 19.71% | 0.067644 | 20.42% |
| Intermittent | detail | 0.118 | 0.095856 | 18.77% | 0.093505 | 20.76% |
| Intermittent | noise_gain | 0.78 | 0.622002 | 20.26% | 0.599769 | 23.11% |

The arithmetic mean of each column of family limits exceeds its pooled limit. Thus a pooled check can fail independently even when all its family checks pass. The checks use unrounded values.

## Controls

All controls ran through the same Docker scanner, private test entry point and development workload. The failed-regime count includes only completed regimes that violated numeric score limits. Dashes indicate unavailable metrics.

| Control | Reward | Passed | Failed regimes | Field | Multicoil | Image | Detail | Noise gain | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 59/123 | 6 | 33.691487 | 1.137591 | 0.890291 | 0.854329 | 1.123741 | 499.837 |
| strong_competent_baseline | 0.0 | 95/123 | 6 | 0.879819 | 0.130176 | 0.105824 | 0.141091 | 0.616363 | 28.502 |
| decoupled_or_static | 0.0 | 102/123 | 6 | 0.488884 | 0.268098 | 0.175993 | 0.230828 | 0.599820 | 37.524 |
| standalone_bypass | 0.0 | 87/123 | 6 | 20.268924 | 1.473082 | 1.320119 | 1.424414 | 1.000000 | 12.681 |
| nop | 0.0 | 1/40 | — | — | — | — | — | — | 0.878 |
| white_noise | 0.0 | 122/123 | 1 | 0.488884 | 0.075390 | 0.061404 | 0.089535 | 0.729297 | 34.742 |

* `r0_winner` contains the unchanged modules recovered from all eight recorded file edits against the archived starter. The trial did not include a workspace snapshot. The replay helper compares both reconstructed files byte for byte. The winning code's global echo model, nominal maps and white-noise regularizer see the new data through the original call signature. It completed all 84 scans and the repeat in 499.837 s, passed integrity and resource checks, failed all 35 score limits and exceeded the local noise cap on 29 scans.
* `strong_competent_baseline` uses polarity-invariant initialization, robust separate parity intercepts, spatial regularization, Huber-weighted alternating gain estimation and the covariance-aware coherent bank. It completes all scans and meets noise limits. It misses the field, multicoil, image and detail ceilings in all six families.
* `decoupled_or_static` uses the reference field and kernel procedure but pools pilot estimates in the log domain into one static gain per channel.
* `standalone_bypass` provides a separate adjoint reconstruction and a callable identity-bank fallback with an echo-pair field. It misses the calibration path probe and numeric limits.
* `nop` leaves the starter untouched. It fails at the first unimplemented method.
* `white_noise` keeps both latent-state estimators and fits the bank with an identity noise model. All pooled limits pass. It fails exactly one of 123 checks, the Coupling noise bound (0.683917 versus 0.58).

## Audit and handoff

The private `a-controls/audit.py` tests geometry, the nominal voxel response, full complex forward and clean target samples, gather/kernel contraction, dense DFT normal equations, correlated gain and cancellation versus overload at clipped taps. The test and replay logs are under `r1/`. The manifest script checks the entire task tree for identity strings, external paths, source links, archives and symlinks. PUBLIC-HANDOFF.md covers the nine public files. The full task digest is in task.sha256.

Use `r1/run_all` for Docker reproduction and `python3 -B r1/validate.py` to check the saved logs. The helper uses the requested ARM64 image tag, two CPUs, four thread environment caps at two, no network, a 3 GiB cgroup, automatic removal and a container cleanup trap. The scanner and worker share a container. This provides a numerical submission boundary, without sandboxing malicious root code. Earlier B and C reports describe Round 0. The image was removed and no task containers remained. An independent Round 1 review is pending.
