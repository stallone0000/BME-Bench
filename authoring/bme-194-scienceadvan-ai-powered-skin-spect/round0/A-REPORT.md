# Role A engineering report

## Scope and execution

The task is a deterministic palm hyperspectral acquisition and reconstruction problem in the T10_TDST diagnostic imaging subdomain. See PROVENANCE.md for the full-text crosswalk, pinned source and weight provenance. I selected CPU-only execution because a complete detector-to-logit verification runs offline on two ARM64 cores within the budget. No GPU reservation, additional installs or network dependencies. The test targets signal preservation, with no simulated sepsis labels, clinical claims or retraining.

- A simultaneous monitor constrains the time-varying lamp spectrum. A five-tap, wavelength-dependent optical footprint couples adjacent scan lines before the sensor applies white/dark calibration, detector noise, intermittent impulses, clipped counts and saturated channel blocks. A shared five-component optical-density field controls both the native tissue targets and the clean model input. Every phantom has 48 × 52 × 100 detector samples, 48 × 52 × 5 latent coefficients and a circular binned-palm ROI. Ground truth lives in the scoring process. Each candidate receives only measured arrays, mask and instrument descriptors. The bench uses effective spectral profiles in place of empirical patient spectra.
- The driver runs the upstream binary decoder, adapted calibration and parameter-image interfaces, normalization, region cropping, interpolation, image classifier wrapper, full learned encoder and two-class head. The two solver hooks extend the trimmed classes with robust calibration and native recovery. The vendor indices are excluded. The submitted five optical coefficients determine the three scored tissue maps. The verifier checks the protected ASTs outside these bodies, frozen code and tensor hashes before and after execution. The driver invokes both methods. The separate numerical baseline and the reference both use that path. A standalone executable with the same file protocol cannot substitute for it.
- The model evaluates 96 images per suite across 48 estimate/truth pairs on 224 × 224 × 100 inputs. An independent comparison against the loaded timm model gave exact logit agreement on a seeded test batch. The ROI test also checked zero outside the circle and unit spectral mass inside (logs/model-check). The public smoke exercised decoding and both methods on one tiny interface example.
- Instrument regimes numbered 0–11 in the logs target reference conditions, broad line spread, chromatic displacement, high detector noise, frequent detector impulses, extended band loss, monitor drift, low oxygen with high water load, low blood load, narrow vessel detail, high shading contrast and combined faults, respectively. Each regime has four scans stratified by orientation, with distinct seeded anatomy, optical fluctuations, faults and noise. Only one schema smoke is public.
- Hard limits enforce positive bounded gain, unit-range optical coefficients, total blood load in [0.1,1], finite arrays over the entire rectangular field and a valid pipeline. Continuous errors on spectra, oxygen, paired loads, differential detail and learned response penalize loss of fine spatial contrast or physiological content. Together with lamp accuracy these produce six pooled and 72 local tests. No trade across gates can compensate for a miss.

## Reference and controls

The reference fits a robust lamp response to all strips. Its inverse uses a robust per-pixel spectral initialization, then jointly optimizes the five fields through the exponential reflectance and spatially varying instrument stencil. The transpose folds replicated endpoints back into the correct columns. A spectrally preconditioned optimizer combines a heavy-tailed count likelihood with first differences and a robust directional curvature penalty. The latter admits correlated fine-scale optical changes along vessels and wet oxygen-poor patches. The priors are approximate and do not use seeded anatomy or scan identity. A first-order-only pilot was less accurate, particularly on differential detail.

Private controls in a-controls are installed by the same runner. The untouched and standalone controls encounter the missing gain method. The latter supplies a working independent binary reader with median reference correction and spectral inversion. The static control uses nominal lamp power and inverts attenuation independently at each pixel. The strong control uses robust monitor regression, exact wavelength-specific replicated-boundary scan matrices, residual winsorization and gap prediction, three progressively regularized deconvolutions, propagated noise scales, iteratively reweighted spectral inversion and joint bilateral smoothing. It estimates both outputs and completes all scoring stages. Its primary limitation is the separation of spatial deblurring and spectral inference.

## Validation protocol

The initial response metric gave each of the four encoder stages equal weight. Seed 530196702 passed but retained only 2.3% worst-case response margin. I treated that suite as calibration data, examined layer contributions (profile.py, logs/profile), and changed response aggregation to reflect the spatial sampling of the network. Giving each location equal weight across maps emphasizes fine spatial detail while retaining all four levels and the final logits. The model supplies 56², 28², 14² and 7² sites, confirmed in logs/extra-check. This reduced the relative shift in worst response from 22% to 5.3% between the two calibration suites. The remaining axes and their thresholds were unchanged.

The final image was built from environment/ using only the authorized base and tag. All controls and reference runs used disposable, offline, two-core, 3 GiB containers with all four thread limits set to 2. The standard runner is run.sh. Dev uses seed 374256. The fresh independent suite uses seed 862591473, chosen after fixing the estimator, response definition and limits. It differs in the master seed only. Both suites were run twice in new containers using solution/solve.sh. All tables below use the final verifier only. The temporary tag was removed after testing.

Contract review covered cube endianness, scan axis and orientation, spectral centers, temporal context, reference timing, receiving-column convention, kernel taps, sensor-edge replication, saturation and rounding, native mask, inclusive crop, interpolation and padding, finite output bounds, pooling and exact threshold ties. No choice between predictions is required. The limits do not depend on speed. The grader measures performance against known optical fields and a single frozen model. It does not validate a clinical device or estimate patient outcomes. No actual frontier-agent trial was performed.

## Reference margins

Each row is a binding upper bound. Headroom is 100 × (limit − value) / limit. For local ceilings the value is the maximum of the 12 regime means for that metric. The verifier compares unrounded scores. Raw per-regime scores are in the corresponding logs.

| Gate | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Pooled Log gain | 0.002400 | 0.001972155 | 17.83% | 0.001959570 | 18.35% |
| Pooled Spectrum | 0.004400 | 0.003601773 | 18.14% | 0.003605864 | 18.05% |
| Pooled Oxygen | 0.025200 | 0.020646246 | 18.07% | 0.020700390 | 17.86% |
| Pooled Loads | 0.012950 | 0.010610575 | 18.07% | 0.010627298 | 17.94% |
| Pooled Detail | 0.020800 | 0.017043941 | 18.06% | 0.017034972 | 18.10% |
| Pooled Response | 0.013850 | 0.011254002 | 18.74% | 0.011170170 | 19.35% |
| Worst Log gain | 0.003600 | 0.002910006 | 19.17% | 0.002942189 | 18.27% |
| Worst Spectrum | 0.005810 | 0.004742831 | 18.37% | 0.004641595 | 20.11% |
| Worst Oxygen | 0.033400 | 0.027170464 | 18.65% | 0.025999132 | 22.16% |
| Worst Loads | 0.016600 | 0.013468965 | 18.86% | 0.013257830 | 20.13% |
| Worst Detail | 0.026700 | 0.021717676 | 18.66% | 0.021226502 | 20.50% |
| Worst Response | 0.019900 | 0.015790142 | 20.65% | 0.015581534 | 21.70% |

| Clean container | Reward | Verifier seconds | Timeout factor | Cgroup peak MiB |
|---|---:|---:|---:|---:|
| Dev 1 | 1.0 | 73.428 | 8.17× | 733.4 |
| Dev 2 | 1.0 | 97.786 | 6.14× | 729.9 |
| Independent 1 | 1.0 | 81.298 | 7.38× | 733.1 |
| Independent 2 | 1.0 | 78.439 | 7.65× | 730.7 |

Both runs of each suite agree on every reported score to nine decimal places. Both hooks executed in all 48 scans per run. No shape, type, finite-value, range, integrity or resource failures were observed. The discrete gates require 100% compliance with no tolerance.

## Control audit

| Control | Reward | Failed pooled axes | Regimes missing ≥2 local ceilings |
|---|---:|---|---:|
| nop | 0.0 | Entry point incomplete | N/A |
| standalone_bypass | 0.0 | Entry point incomplete | N/A |
| decoupled_or_static | 0.0 | Log gain, Spectrum, Oxygen, Loads, Detail, Response | 12/12 |
| strong_competent_baseline | 0.0 | Spectrum, Oxygen, Loads, Detail, Response | 11/12 |

### Strong numerical baseline

| Regime | Gain | Spectrum | Oxygen | Loads | Detail | Response | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.00140419 | 0.00522667 | 0.02315527 | 0.01622672 | 0.02417095 | 0.01703223 |  |
| 1 | 0.00178078 | 0.00644877 | 0.02981849 | 0.01944853 | 0.03042066 | 0.02356290 | Spectrum, Loads, Detail, Response |
| 2 | 0.00147105 | 0.00572839 | 0.02793992 | 0.01779269 | 0.02682613 | 0.02079886 | Loads, Detail, Response |
| 3 | 0.00234148 | 0.00623233 | 0.03963002 | 0.02123182 | 0.03931170 | 0.01828213 | Spectrum, Oxygen, Loads, Detail |
| 4 | 0.00257907 | 0.00573534 | 0.03253446 | 0.01898485 | 0.03220578 | 0.01703544 | Loads, Detail |
| 5 | 0.00172435 | 0.00596306 | 0.03689566 | 0.01865064 | 0.03317379 | 0.02220414 | Spectrum, Oxygen, Loads, Detail, Response |
| 6 | 0.00306185 | 0.00544208 | 0.02893818 | 0.01793387 | 0.02831782 | 0.01452148 | Loads, Detail |
| 7 | 0.00210235 | 0.00582534 | 0.02972504 | 0.01857927 | 0.02982301 | 0.02011420 | Spectrum, Loads, Detail, Response |
| 8 | 0.00192399 | 0.00642636 | 0.02990157 | 0.01797020 | 0.02892066 | 0.02781769 | Spectrum, Loads, Detail, Response |
| 9 | 0.00197682 | 0.00715440 | 0.04198571 | 0.02266438 | 0.03891109 | 0.02641367 | Spectrum, Oxygen, Loads, Detail, Response |
| 10 | 0.00194234 | 0.00593964 | 0.03122073 | 0.01963097 | 0.03220854 | 0.01770461 | Spectrum, Loads, Detail |
| 11 | 0.00292169 | 0.00727380 | 0.04788251 | 0.02365345 | 0.04322481 | 0.02466843 | Spectrum, Oxygen, Loads, Detail, Response |
| Pooled | 0.00210250 | 0.00611635 | 0.03330230 | 0.01939728 | 0.03229291 | 0.02084632 | Spectrum, Oxygen, Loads, Detail, Response |
