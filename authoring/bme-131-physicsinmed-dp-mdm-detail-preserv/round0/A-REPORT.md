# Role A repair verification

## Evidence and physical design

The frozen Role B oracle and adaptive solver each scored 1.0 on 20/20 checks in the offline rerun. See repair/original-*/results.json. The original files remain under regression. The old 0.0200 maximum inlier limit gave only 11.81% reserve. Even encoding the exact object and shot parameters gives 0.018061611 and 0.018152806 on scans 08 and 09 against noisy inliers. Requiring 0.017 would reward fitting noise. The revised test retains the raw residual, lowers its mean cap and resets its maximum for the high-noise acquisitions. The first twelve acquisitions, including interference labels, are unchanged. The adaptive and fixed-width implementations come from a byte-identical copy of b-controls/implement.py under a-controls.

The 18 scans couple partial-volume boundaries and curvilinear detail with spatially varying complex sensitivity, shot phase ramps, noisy independent navigators and coil-specific contamination. The first twelve cover small reference grids, periodic lines in both directions, motion at parameter bounds, impulsive interference, unequal noise and variable density. Four additional scans combine 37–41% peripheral coverage with opposing motion or frequent spikes. Two large variable-density acquisitions add unequal receiver noise at up to 104 × 112. The calibration measure combines complex object error and unwrapped phase-ramp RMS in quadrature so both absolute phase and segment calibration matter. Every scan has separate ceilings, alongside six equal-weight means.

The fixed engine initializes the reference spectrum via the upstream patch lift, rank truncation and normalized fold. Every level traverses weighted global and two nested detail bands, each with reverse predictor and corrector means and measured-sample consistency. The oracle supplies adaptive magnitude regularization and a shared smooth phase fit with stronger penalties on higher spatial orders. Navigator information anchors robust shot updates. Receiver gains incorporate coil precision as model uncertainty falls. This is deterministic analytic inference on synthetic acquisitions. No clinical claim, model training or external checkpoints are required.

The isolated operator checks in repair/physics.log show relative errors of 1.20e-7 for Fourier inversion and 8.89e-8 for patch lift and fold. The reference modifies only the editable portions of the two upstream adaptations. See PROVENANCE.md for the operator mapping.

The parent independently encodes and scores in double precision. A fresh unprivileged worker receives only the acquisition. Fixed code and prefix hashes, array checks and call tracing require 1 patch projection, 300 encodes, 151 decodes, 150 reverse means and 150 ordered calls to each editable component per scan. Both controls and oracle must pass integration and bytewise replay. The check is instrumentation for ordinary submissions, without hostile Python isolation guarantees. Worker RSS is checked separately and Docker caps the entire verification container at 2800 MiB during this audit.

## Reproduction

Run ./gate.sh here. It builds the specified ARM64 image, runs the smoke and round trips, then uses replay.sh with networking disabled and two CPU cores. Developer seeds start at 131590. A second seed block starting at 708342 regenerates anatomy, coils, shots, masks, interference and noise. After initial validation on that block, I adjusted the calibration, detail and unseen limits and ran the full gate again. The additional blind block starting at 612786 was first run after this freeze. Its worst calibration reserve of 28.98% prompted a final tightening of four ceilings (mean calibration, maximum calibration, magnitude and inlier). No controls, acquisitions, score formulas or oracle code changed in that step. All three blocks were replayed at the final limits. The blind designation refers to first exposure before this last tightening. Only the seed changes. Exploratory runs used seed blocks starting at 324159, 853091 and 467280. Logs and full precision metrics live under repair. The oracle repeats matched all 18 image and parameter hashes within each suite. The verifier also checks a fresh replay of scan 05. CPU-only execution uses zero VRAM.

To reproduce the pre-repair regression, run ./replay.sh original oracle adaptive with the built image. The archived test hashes match b-controls/frozen.sha256 under the original relative paths. At the revised limits the adaptive control exceeds five mean ceilings. It fails both detail and unseen on 11 scans including five of the twelve original scans.

The original 0.017 authoring target is superseded by the 0.0221 inlier ceiling with 0.018785 at 15% reserve. On the development scans the revised maximum is 0.017649397. The improvement is in reconstruction quality and calibration of the measurement budget, with negligible change in residual against noisy samples. The maximum inlier limit increased 10.5% while the mean inlier limit dropped from 0.0152 to 0.0122. For the adaptive baseline, mean detail and unseen errors are 0.026335 and 0.025727. Both violate their new limits even without the new calibration metric.

| Suite | Reward | Checks per run | Seconds | Peak cgroup bytes |
|---|---:|---:|---|---:|
| dev × 2 | 1.0 | 26/26 | 75, 58 | 124116992 |
| fresh × 2 | 1.0 | 26/26 | 71, 50 | 125820928 |
| blind × 2 | 1.0 | 26/26 | 73, 60 | 124297216 |

The 600 second budget is 8.00 times the longest run. Peak memory includes the parent and worker. Scan maxima, finite values, bounds, module integrity and exact replay are mandatory. Discrete checks allow zero failures.

## Quantitative reserve

Reserve is 100 × (1 − value / ceiling). Each row uses the same limits on all three suites.

| Axis | Statistic | Ceiling | Dev | Reserve | Validation | Reserve | Blind | Reserve |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| magnitude | mean | 0.00385 | 0.003053975 | 20.68% | 0.003079274 | 20.02% | 0.003029951 | 21.30% |
| detail | mean | 0.0164 | 0.012704014 | 22.54% | 0.013028276 | 20.56% | 0.012868938 | 21.53% |
| unseen | mean | 0.0156 | 0.011933597 | 23.50% | 0.012360991 | 20.76% | 0.012049739 | 22.76% |
| calibration | mean | 0.0048 | 0.003906027 | 18.62% | 0.003816875 | 20.48% | 0.003715841 | 22.59% |
| air | mean | 0.000435 | 0.000343621 | 21.01% | 0.000341488 | 21.50% | 0.000338177 | 22.26% |
| inlier | mean | 0.0122 | 0.009739277 | 20.17% | 0.009652651 | 20.88% | 0.009622072 | 21.13% |
| magnitude | worst | 0.00531 | 0.004371869 | 17.67% | 0.004185827 | 21.17% | 0.004045286 | 23.82% |
| detail | worst | 0.0237 | 0.018045077 | 23.86% | 0.019812713 | 16.40% | 0.019512774 | 17.67% |
| unseen | worst | 0.0214 | 0.016360095 | 23.55% | 0.017448637 | 18.46% | 0.016835642 | 21.33% |
| calibration | worst | 0.00672 | 0.005578011 | 16.99% | 0.005508899 | 18.02% | 0.005113388 | 23.91% |
| air | worst | 0.000755 | 0.000609662 | 19.25% | 0.000607803 | 19.50% | 0.000598319 | 20.75% |
| inlier | worst | 0.0221 | 0.017649397 | 20.14% | 0.017915569 | 18.93% | 0.016819889 | 23.89% |
| peak | worst | 1.12 | 0.882311043 | 21.22% | 0.887761505 | 20.74% | 0.882901356 | 21.17% |

## Wrong controls on the development suite

| Control | Reward | Passed | Failed scans | Failed means | Scan IDs failing at least two axes |
|---|---:|---:|---:|---|---|
| nop | 0.0 | 2/26 | 18 | magnitude, detail, unseen, calibration, air, inlier | 00, 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12, 13, 14, 15, 16, 17 |
| standalone_bypass | 0.0 | 2/26 | 18 | magnitude, detail, unseen, calibration, air, inlier | 00, 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12, 13, 14, 15, 16, 17 |
| decoupled_or_static | 0.0 | 2/26 | 18 | magnitude, detail, unseen, calibration, air, inlier | 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12, 13, 14, 15, 16, 17 |
| strong_competent_baseline | 0.0 | 7/26 | 14 | magnitude, detail, unseen, calibration, air | 00, 01, 02, 03, 05, 07, 08, 09, 12, 13, 14, 15 |
| strong | 0.0 | 2/26 | 18 | magnitude, detail, unseen, calibration, air, inlier | 00, 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12, 13, 14, 15, 16, 17 |
| adaptive | 0.0 | 7/26 | 14 | magnitude, detail, unseen, calibration, air | 00, 01, 02, 03, 08, 09, 12, 13, 14, 15, 16, 17 |

The standalone conjugate-gradient reconstruction runs separately in check-extra.sh. Its excluded file changes zero scored outputs. Static uses navigator-only calibration with a constant gain. The additional competent baseline combines robust shot updates and accelerated TV. Strong and adaptive are the two Role B joint complex TV controls. The final column counts simultaneous scan-level violations, excluding mean failures.
