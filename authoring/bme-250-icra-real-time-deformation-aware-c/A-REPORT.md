# Role A engineering report

## Scope and execution

The fit gate passed. The pinned repository has a working post-segmentation pipeline. See PROVENANCE.md for the exact mapping and limits. The missing proprietary acquisition library is outside the segmentation-to-control boundary. This CPU-only benchmark models robot placement on synthetic tissue and does not validate a medical device. The repository had no explicit license file. Review redistribution rights before external publication.

Ten regimes have 64 independent trials each and two have 144 each, balanced over the two fractional depths and two shaft speed caps. The drive integrates its previous command before consuming the next. Each update builds a new 5 × 224 × 160 uint8 label volume from the actual tip, slopes, drifting layers, pressure indentation, ruptured or intact membrane, speed-dependent relaxation and lagging RPE response. The hidden parameter families vary thickness, rupture load, spatial footprint, decay, oscillation, occlusion, patch intensity, truncation and depth noise jointly. A change of command changes the next physical travel after latency, all subsequent observations and the hold result. No stored action replay, training, wall-time objective or GPU is involved.

The supplied class extracts first hits on axis 1 and forms the maps. The candidate must implement the two point-cloud methods and the servo inside two designated modules. DepthCalculator evaluates a one-ray subpixel reconstruction at every decision. The simulator executes the original quaternion-to-velocity transform at every interval, including braking and hold. check_source.py verified syntax-tree identity of the depth and robot methods and exact equality of all three clouds and both maps on 12 volume tests against the read-only original. Coordinate gathering and scattering were vectorized. Ray depth is stored contiguously for first-hit reduction using a two-value minimum mask. See logs/equivalence.log. Source digests reject an untouched hook module or changes to fixed modules. An isolated worker receives the current volume and telemetry via a binary pipe and never receives a truth field or future sample. These checks enforce the functional interface. They do not provide a security sandbox.

## Reference and validation

The tracker transforms bevel endpoints to the starting encoder frame and accumulates a bounded likelihood of truncation, quantization and spurious extensions. It fuses shaft offsets over time. Robust local regression with radial terms separates curvature from shadow and patch artifacts. Far-field measurements and the pre-contact surfaces anchor the loaded displacement. The servo forecasts common motion with a periodic covariance model, projects residual tissue relaxation, accounts for the irrevocable command and brakes against the predicted hold location. Faster travel leaves less evidence for estimating censored endpoints and less time to observe recoil. Conservative early braking can reduce deep excursions while increasing shallow error.

A first 72-trial-per-regime pilot passed but had insufficient headroom on terminal metrics. After the motion forecast was added, another pilot had a near-binding individual regime. These are calibration observations only. An expanded timing run used 144 insertions per family. To stay within budget under contention, the final benchmark takes the first 32 from each random stream in ten families. The highest bulk-motion amplitude and highest dropout families retain 72 per stream for stable worst-case estimates. No outcomes are removed within these blocks. Each family has equal weight. The solver and five pooled limits were frozen before the independent test. Timing and observed variance informed this sample allocation. Final development uses seeds 870137 and 109452713. The first independent check uses seeds 63301791 and 63301792. An additional blind replication uses 81520371 and 81520372, chosen after fixing the final allocation. The extra replication passed with the original limits but showed worst-family layer and hold headroom of 14.63% and 25.68%. The final guard limits changed from 4.85 to 4.90 µm and 13.05 to 12.65 µm respectively. No algorithm or data changed in that recalibration. These runs test generalization to seeds unseen during solver development. The two guard thresholds themselves have been calibrated on those results. Each suite runs 928 insertions. No pilot is counted as a final blind run. Metrics and violations were identical at logged precision for both runs of each of the three suites.

Headroom is 100 × (ceiling − achieved) / ceiling. The second block takes the maximum of each metric over the 12 regimes. Units are µm except duration ratio.

| Lock | Axis | Ceiling | Dev | Margin | Independent | Margin | Blind replication | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pool | tip | 4.15 | 3.31726 | 20.07% | 3.44649 | 16.95% | 3.48732 | 15.97% |
| Pool | layers | 4.15 | 3.39186 | 18.27% | 3.35736 | 19.10% | 3.48767 | 15.96% |
| Pool | hold | 10.85 | 8.59987 | 20.74% | 8.52474 | 21.43% | 8.48683 | 21.78% |
| Pool | deep | 7.85 | 6.08282 | 22.51% | 6.52001 | 16.94% | 6.19118 | 21.13% |
| Pool | duration | 1.65 | 1.34277 | 18.62% | 1.33088 | 19.34% | 1.33083 | 19.34% |
| Worst | tip | 5.78 | 4.45174 | 22.98% | 4.55614 | 21.17% | 4.54532 | 21.36% |
| Worst | layers | 4.9 | 4.03102 | 17.73% | 3.76876 | 23.09% | 4.14046 | 15.50% |
| Worst | hold | 12.65 | 10.50689 | 16.94% | 10.15946 | 19.69% | 9.69933 | 23.33% |
| Worst | deep | 11.12 | 9.28239 | 16.53% | 9.03753 | 18.73% | 8.58577 | 22.79% |
| Worst | duration | 1.73 | 1.41004 | 18.49% | 1.38880 | 19.72% | 1.37066 | 20.77% |

All six reference runs scored 1.0. Each had 928 timely stops and penetrations, zero clearance and hold safety violations, zero invalid estimates, and zero failed regimes. These are hard gates with no allowed failures. The independent trials change all random streams while retaining the same physical families.

| Suite | Repeat | Verifier s | 600 s / elapsed | Combined peak KiB | Container peak bytes |
|---|---:|---:|---:|---:|---:|
| dev | 1 | 50.226 | 11.95× | 102056 | 57380864 |
| dev | 2 | 46.248 | 12.97× | 102280 | 58314752 |
| 63301791 | 1 | 39.55 | 15.17× | 101760 | 57511936 |
| 63301791 | 2 | 47.05 | 12.75× | 102084 | 57614336 |
| 81520371 | 1 | 47.088 | 12.74× | 102400 | 58044416 |
| 81520371 | 2 | 48.161 | 12.46× | 102528 | 57282560 |

## Wrong controls

| Control | Reward | Tip | Layers | Hold | Deep | Duration | Unsafe trials | Failed regimes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | integration failure | — | — | — | — | — | — |
| standalone_bypass | 0.0 | integration failure | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 5.35873 | 8.12309 | 38.08626 | 18.01672 | 1.17894 | 184 | 12 |
| strong_competent_baseline | 0.0 | 5.19493 | 8.12304 | 12.46413 | 13.08166 | 1.29514 | 0 | 12 |

The untouched workspace and a separate raw-label tracker with feed-forward servo both leave the mandatory methods untouched. The static control uses the strong tracker, fixes the initial anatomical goal and compensates the pending command. The strong feedback baseline fits a known-angle robust line, rejects disconnected support, fuses censored endpoint quantiles using the encoder, reconstructs each surface with six rounds of spatially weighted robust quadratic fitting and uses an alpha-beta predictor with queue compensation and recoil reserve. It is faster than the reference. Its pooled failures are tip, layers, hold, deep. It exceeds at least two regime limits in 9 families.

| Regime | Tip | Layers | Hold | Deep | Duration | Failed ceilings |
|---|---:|---:|---:|---:|---:|---|
| 0 | 3.45357 | 6.60624 | 8.91967 | 9.89326 | 1.29819 | layers |
| 1 | 5.09244 | 8.53621 | 10.43420 | 9.97992 | 1.29761 | layers |
| 2 | 4.61796 | 6.88056 | 11.68644 | 12.31274 | 1.26917 | layers, deep |
| 3 | 3.46062 | 10.01041 | 13.36226 | 13.75397 | 1.26309 | layers, hold, deep |
| 4 | 3.93947 | 6.23969 | 11.38172 | 11.99594 | 1.35271 | layers, deep |
| 5 | 7.39891 | 8.38524 | 13.02849 | 16.68915 | 1.28543 | tip, layers, hold, deep |
| 6 | 3.90375 | 7.29428 | 13.64613 | 13.11307 | 1.29838 | layers, hold, deep |
| 7 | 5.49748 | 8.46352 | 11.42928 | 7.23903 | 1.29380 | layers |
| 8 | 5.79163 | 8.97331 | 12.26069 | 12.45487 | 1.31521 | tip, layers, deep |
| 9 | 5.05261 | 7.65589 | 14.70485 | 16.98176 | 1.28086 | layers, hold, deep |
| 10 | 6.35007 | 9.66962 | 15.04302 | 16.52927 | 1.28932 | tip, layers, hold, deep |
| 11 | 7.78068 | 8.76157 | 13.67283 | 12.32065 | 1.29793 | tip, layers, hold, deep |

## Reproduction and audit

Use the private run script with argument build, then final-runs dev and final-runs 63301791, followed by final-runs 81520371. Use run with each control name for the four development controls. Each invocation starts a fresh offline container with two CPUs, two library threads, 3 GiB memory and automatic removal. Only the suite seed assignment changes for independent runs. Logs include each regime, pooled metrics, failures, elapsed seconds and memory. The final line is cgroup memory.peak in bytes. Archived pilot logs under logs/calibration are excluded. Before repacking depth rays, one full run took 125.604 s on the shared machine. The prelayout logs document this. The optimized layout matched the original extraction. An expanded repeat under host contention was interrupted to resize the suite. The final allocation preserves the balanced design. Harbor parsed the TOML with a 600 s verifier timeout. The single smoke check rejected unfinished hooks and accepted the reference. No independent frontier model trial was run.

The public contract fixes pixel origins and first-hit semantics, crop edges, terminal rounding, simultaneous exposure, delay, cumulative shaft travel, stop and post-stop endpoints, true-location scoring, aggregation order and inclusive limits. All test and reference materials are excluded from the build context. PUBLIC-HANDOFF.md records the public checksums and anonymity scan.
