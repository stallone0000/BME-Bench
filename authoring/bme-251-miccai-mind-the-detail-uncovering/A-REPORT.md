# Role A · Round 1

## Task and scope

This is one deterministic CPU search policy in a multicoil MRI reconstruction loop. Upstream commit `fa01135ae6032375771bbb30f70a81cbc4599ddf` supplies the acquisition, projection and diversity-search design. See `PROVENANCE.md` for the mapping and `UPSTREAM-LICENSE` for redistribution. The archived and current engine and physics hashes agree. They retain centered Cartesian encoding, coil adjoints, finite CG, measured-line replacement, radius projection and sequential differentiated box-feature updates. The reference consumes corrected images in both feedback rounds. The synthetic follow-up model, explicit patch features and quantitative targets are benchmark adaptations. No clinical accuracy or detector-training claims are made.

## Structural change

The previous winner fit a smooth complex field and four in-phase foci under a row-wise SENSE model. The new acquisitions put multiple boxes on common readouts. All six sites have signed local quadrature signal, with separate shapes and centers. Only three to five also carry an in-phase contrast change. A first-order registration residual along anatomical gradients, smooth scanner drift and random high-noise acquired lines compete with those local components. Magnitude-only detection can mistake phase for contrast. Suppressing phase also destroys true tissue in inactive boxes.

Four strata span 4/25, 3/22, 4/20 and 3/17 coils/sampled columns with different views, masks, displacement, phase and noise distributions. Each contains 48 freshly generated slices. The verifier checks five equally aggregated losses both per stratum and pooled. It also tests unnormalized displacement and measurement consistency on every final image and on four boundary probes. Bracket includes endpoint error and spatial half-difference fidelity, so projection-equivalent distortions cost extra. The pooled limits are below the averages of the individual ceilings. The 3 GiB verification budget, two CPUs, per-worker timeouts and 600 second full timeout are resource constraints. The public smoke uses only a small artificial input.

The oracle uses a shared displacement and drift subspace, complex unmixing, coupled real Gauss–Newton updates for both channels and a residual shape correction. It compensates noise in weakly measured modes and calibrates contrast through the two engine feedback rounds. The strong baseline uses the same joint motion and phase fit with elliptical profiles and gradient-supported contrast feedback. It achieves a lower pooled acquisition residual than the reference, but loses spatial fidelity. The static control applies a fixed region gain to a regularized SENSE estimate. The standalone control submits two independently regularized reconstructions through valid hooks. The no-op submits the untouched starter.

## Recovery and replay

`r1/recover.py` replays the eight recorded writes and edits from the winning trial into `a-controls/r0_winner/method.py`. It checks the 22,559 bytes and 454 lines recorded just before the final edit. The final source has 22,442 bytes, 452 lines and SHA-256 `59d9f8fba6dd75589ac5e2fd498511b7c49c1195876f52c88b6a1fdfa47eedc3`. Docker replay using the archived verifier scored 1.0 and matched all 60 original stratum measurements, five pooled values and both maxima at logged precision. See `r1/replay-proof.json` and `r1/replay/`. The Round 1 run log records the identical method hash. It passed the 13 integrity, determinism, boundary, resource and hard-limit checks and failed every stratum plus all five pooled losses. The drop to 0.0 therefore comes from reconstruction errors.

## Docker evidence

`r1/docker.sh` uses the requested native ARM64 image tag, automatic removal, 2 CPUs, four thread variables set to 2, a 4096 MiB container limit and disabled network. The test entry point pins each of two workers to one thread. `r1/run.sh` executes the official solve script or copies one unchanged control, then runs the full verifier. Wall time is measured around the entire test entry point. Each run has separate logs. All policies passed integrity and replay checks.

| Run | Reward | Passed | Failed strata | Wall s | Peak MiB | Detail | Edge | Spill | Bracket | Residual |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 22/22 | none | 54.447 | 1715.8 | 0.054106 | 0.122339 | 0.198172 | 0.030436 | 0.151485 |
| fresh1 | 1.0 | 22/22 | none | 50.894 | 1716.3 | 0.054468 | 0.122083 | 0.200283 | 0.030468 | 0.150238 |
| fresh2 | 1.0 | 22/22 | none | 40.233 | 1705.7 | 0.055276 | 0.123648 | 0.199473 | 0.030717 | 0.151379 |
| repeat | 1.0 | 22/22 | none | 30.776 | 1709.4 | 0.054106 | 0.122339 | 0.198172 | 0.030436 | 0.151485 |
| r0_winner | 0.0 | 13/22 | [1, 2, 3, 4] | 183.194 | 1783.2 | 0.644683 | 0.707083 | 0.697424 | 0.215292 | 0.217524 |
| strong_competent_baseline | 0.0 | 15/22 | [1, 2, 3, 4] | 32.420 | 1714.6 | 0.082522 | 0.187186 | 0.250952 | 0.036936 | 0.139890 |
| decoupled_or_static | 0.0 | 14/22 | [1, 2, 3, 4] | 19.715 | 1526.1 | 0.711752 | 0.851175 | 0.753829 | 0.662757 | 0.135265 |
| standalone_bypass | 0.0 | 14/22 | [1, 2, 3, 4] | 26.612 | 1510.9 | 0.700288 | 0.863366 | 0.854389 | 0.742961 | 0.133057 |
| nop | 0.0 | 14/22 | [1, 2, 3, 4] | 27.139 | 1507.9 | 0.754041 | 0.877307 | 0.670787 | 0.829279 | 0.153460 |

## Oracle headroom

Each entry is 100 × (1 − value / ceiling). These are percentages from the full-precision reports. The physical columns below use the larger of the main and boundary maxima. Compute and memory are reported separately.

| Run | Scope | Detail | Edge | Spill | Bracket | Residual |
|---|---|---:|---:|---:|---:|---:|
| dev | 1 | 21.326 | 20.895 | 20.516 | 19.743 | 19.899 |
| dev | 2 | 19.632 | 18.691 | 19.837 | 21.000 | 19.800 |
| dev | 3 | 20.610 | 19.670 | 20.259 | 21.059 | 20.556 |
| dev | 4 | 20.413 | 19.973 | 20.070 | 20.005 | 19.439 |
| dev | pool | 18.638 | 17.893 | 18.448 | 18.402 | 18.116 |
| fresh1 | 1 | 21.236 | 22.538 | 20.245 | 21.413 | 20.904 |
| fresh1 | 2 | 19.833 | 19.237 | 18.940 | 18.335 | 20.043 |
| fresh1 | 3 | 19.773 | 19.152 | 18.837 | 19.468 | 20.200 |
| fresh1 | 4 | 19.340 | 19.484 | 19.271 | 21.867 | 21.277 |
| fresh1 | pool | 18.093 | 18.065 | 17.579 | 18.315 | 18.790 |
| fresh2 | 1 | 18.130 | 17.679 | 20.209 | 20.022 | 19.440 |
| fresh2 | 2 | 18.773 | 18.921 | 19.183 | 18.782 | 18.864 |
| fresh2 | 3 | 21.625 | 22.184 | 20.085 | 19.412 | 21.167 |
| fresh2 | 4 | 16.592 | 16.816 | 19.128 | 20.431 | 20.078 |
| fresh2 | pool | 16.879 | 17.015 | 17.913 | 17.649 | 18.173 |

| Run | Displacement margin % | Measurement margin % | Runtime factor |
|---|---:|---:|---:|
| dev | 19.708 | 18.760 | 11.02× |
| fresh1 | 19.640 | 18.166 | 11.79× |
| fresh2 | 19.928 | 19.426 | 14.91× |
| repeat | 19.708 | 18.760 | 19.50× |

## Reproducibility and fairness

Development used main seeds 804332 and 283901. The packaged verifier uses 804332 and boundary seed 558101. The independent main and boundary seed pairs were drawn after freezing `r1/frozen.sha256`. They are recorded in `r1/fresh-seeds.txt`. The two private verifier copies differ only in their seed defaults. The full repeat matched development across all reported reconstruction values. Results apply to these tested seeds.

Run `python3 r1/check.py` from this directory to rebuild the numerical evidence. Each candidate directory also contains the raw report and reward. Both starter and oracle passed the smoke check. `r1/invariants.py` independently checked all 196 cases for tensor and geometric consistency, coil normalization, support, Torch forward-model agreement and analytical responses to exact, collapsed, biased, swapped and quadrature-distorted alternatives. The blind text and symlink audit regenerated `PUBLIC-HANDOFF.md`. Worker input contains only acquisition tensors. The parent retains the truth and computes losses separately. The worker and integrity checks assume compliance with the documented restrictions on process and filesystem access.

The earlier B and C reports refer to Round 0. The Round 1 package is ready for independent verification.
