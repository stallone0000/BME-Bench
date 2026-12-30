# Role A streaming EEG repair

The Round 1 blind audit found two defects. Its distribution exposed a calibration bias in the earlier private fixtures. Its long and periodic burst examples also showed that enforcing every stopband direction exactly can amplify quantization error and corrupt predictor history. The older Role C receipts cover a previous independent-epoch task. All results below come from new CPU Docker runs.

## Acquisition and reference

Four 48-second scalp recordings each contain three successive four-epoch periods. The four settings vary feature widths, timing skew, electrode loading and source profile. The periods emphasize posterior alpha, sharp and slow transients, then focal muscle activity. Contacts reset at their boundaries while the common-average 4–16 Hz template persists. A separate two-epoch replay checks fresh-instrument isolation. Each graded suite recovers 291,840 erased samples across 19 leads. No patient data or treatment recommendations are involved.

The transmitter operates the original patch embedding on a distorted, smoothed predictive residual. The scorer runs the full frozen temporal and spatial attention encoder and signal-dependent scale aggregator on unfiltered clean and recovered waveforms. The parent loads the protected source prefix, retains the targets and releases one epoch per call over a private socket. A receiver must commit before it gets another input. The worker checks input preservation, model state, forward probes, evaluation mode and CPU execution. The interface assumes compliance with the access rules and does not provide hostile-code isolation against container root.

The original checkpoint and source are identified in PROVENANCE.md. The Docker comparison in `r2/model.log` verified all 449 arrays and 663,006 state elements byte for byte, and the largest sampled Jacobian discrepancy from autograd was 2.24e-7. The solver uses those convolution, normalization, spectral and offset weights in the receiver extension. It eliminates observed samples, fits the waveform jointly with two nuisance variables per electrode-second, models the shared two-packet fault budget and updates the predictor only from committed outputs.

## Repairs and calibration

The blind generator now supplies the development signals. All settings draw uniform packet deviations in the same two ranges and independent random coordinate permutations per scale and epoch. The same four burst styles are available in each. The previous private coordinate schedule and profile-dependent noise settings are retired. The final run check follows multi-lead sharing. A merge longer than ten samples is split using an observed sample from an interior gap. One original development lead at zero-based epoch 6 in the first recording had an 11-sample join. The independent geometry audit in `r2/*-geometry.log` checks the final runs and exact counts, rejects periodic masks and checks all 36 coordinate arrays per recording for repeats. The public smoke uses one non-periodic interface fixture.

An independent acquisition check in `r2/physical.py` captured the actual input to the patch network and recomputed the predictor with a two-sided DFT. It fit the two unknown transfer coefficients per 200-sample block after reflected convolution. All 96 epochs met the coefficient bounds and the largest transfer residual was 2.05e-7. Residuals above 0.001 in at least one high-precision packet word identified exactly two affected packets at every lead-second in the sampled data, or 1,824 per recording. The full records are in `r2/*-physical.log`.

The numerical repair screens the triangular factor before inversion. A small reciprocal condition estimate triggers a per-lead SVD. Singular values at or below 1e-4 leave the corresponding waveform directions free for the nonlinear feature fit. Padded columns are decoupled from the solve. The final energy projection rescales only missing samples before computing the next predictor. Smaller lead batches and a shorter noise schedule keep the extra factorization cost manageable.

The retained blind workload with the old thresholds reproduced 36/40. The replay under `r2/b-replay` changes only its table of limits, retaining even the original 11-sample join. Development and a second calibration draw are archived under `r2/oracle-dev-pilot` and `r2/oracle-pilot-1`. Their quality values were used to set the 25 recording and pooled limits and five worst-period comparisons. The pooled caps are stricter than the shared recording limits. Each period has its own hard ceiling of 1.13 times its corresponding recording limit. The maximum ratio for each axis tests all 12 periods independently of pooled performance.


The first new draw passed the reward gate but went down to 12.39% on slope for 40,40,44. The second revision raised the high-skew and high-loading allowances, but another draw changed the hardest recording again. Representation headroom for 36,40,32 fell to 13.86% while 32,36,40 was unusually easy. Both calibration failures and their full receipts remain in `r2/calibration-1` and `r2/calibration-2`.

The final limits treat the four recordings symmetrically. Each axis has one common worst-recording ceiling, a stricter pooled cap and a maximum four-epoch ratio. This protects against difficulty moving between width settings when coordinate selection and contact history change. The verifier enforces the recording maximum by testing all four means individually. Their raw margins appear below, including less demanding recordings. The aggregate margin range in the status file uses all five column maxima, all five pooled values and all five maximum period ratios. The status file also records the range over all individual comparisons.

The final independent draw uses the same full workload with five new seeds generated after hashing the task. There is no per-seed mask or permutation selection. No recordings were dropped. The measured margins apply to the tested suites and are not a guarantee over every possible random draw.

The final limits were also applied to every earlier calibration draw using the raw scores. In the first failed calibration the lowest margin becomes 16.39%. In the second it becomes 20.53%. See `r2/rescore.log` for all rows. The first development suite includes 36 new coordinate arrays per recording and high-precision packet means of 6.469, 6.434, 6.587 and 6.664 millionths in width-table order. The final held-out suite has 6.428, 6.653, 6.321 and 6.509 respectively. These are empirical draws from a common uniform law.

## Measured errors and headroom

On development data the worst four-epoch period set the smallest margin on each of the five metrics (16.31% to 18.30%). On fresh data the pooled limits set it (18.07% to 18.98%). All five pooled and all five worst-recording margins are inside 15% to 24% on both suites. The extra fresh period guards are looser at 26.55% to 27.81%. Some individual recordings have still larger distances to the shared maximum, reaching 29.43% for development slope in 40,40,44. This recording does not determine the maximum. The worst setting for all five metrics changes from 40,32,36 on development to 36,40,32 on the held-out suite.

Each cell shows the measurement followed by 100 × (1 − error / ceiling). Recording and pooled rows are in millionths. Period rows are dimensionless maxima of ratios. The replay column uses the original independent workload with only its 25 caps updated. It did not define period checks.

|Setting|Axis|Ceiling|Dev|Fresh|Blind replay|
|---|---|---:|---:|---:|---:|
|worst_recording|voltage|141|115.6235 (18.00%)|111.7757 (20.73%)|114.9322 (18.49%)|
|worst_recording|slope|62.5|51.2708 (17.97%)|49.2440 (21.21%)|51.0006 (18.40%)|
|worst_recording|rhythm|53.5|43.7839 (18.16%)|42.6331 (20.31%)|43.5157 (18.66%)|
|worst_recording|local_peak|405|332.6263 (17.87%)|319.0305 (21.23%)|330.3390 (18.43%)|
|worst_recording|representation|41|33.0973 (19.27%)|31.8514 (22.31%)|32.9440 (19.65%)|
|pooled|voltage|132|106.9200 (19.00%)|108.1526 (18.07%)|106.4159 (19.38%)|
|pooled|slope|58.5|47.2393 (19.25%)|47.8542 (18.20%)|47.0298 (19.61%)|
|pooled|rhythm|50.5|40.7119 (19.38%)|41.2350 (18.35%)|40.5212 (19.76%)|
|pooled|local_peak|380|307.9951 (18.95%)|311.2851 (18.08%)|306.4890 (19.35%)|
|pooled|representation|38.6|31.1210 (19.38%)|31.2731 (18.98%)|31.0093 (19.66%)|
|worst_period|voltage|1.13|0.9436 (16.50%)|0.8186 (27.56%)|—|
|worst_period|slope|1.13|0.9432 (16.53%)|0.8170 (27.70%)|—|
|worst_period|rhythm|1.13|0.9393 (16.87%)|0.8300 (26.55%)|—|
|worst_period|local_peak|1.13|0.9457 (16.31%)|0.8240 (27.08%)|—|
|worst_period|representation|1.13|0.9232 (18.30%)|0.8157 (27.81%)|—|
|36,40,32|voltage|141|102.4876 (27.31%)|111.7757 (20.73%)|101.9489 (27.70%)|
|36,40,32|slope|62.5|45.3652 (27.42%)|49.2440 (21.21%)|45.0951 (27.85%)|
|36,40,32|rhythm|53.5|39.1228 (26.87%)|42.6331 (20.31%)|38.9859 (27.13%)|
|36,40,32|local_peak|405|293.8412 (27.45%)|319.0305 (21.23%)|292.3517 (27.81%)|
|36,40,32|representation|41|29.9518 (26.95%)|31.8514 (22.31%)|29.8324 (27.24%)|
|40,40,44|voltage|141|100.3155 (28.85%)|107.8744 (23.49%)|99.0805 (29.73%)|
|40,40,44|slope|62.5|44.1061 (29.43%)|47.7152 (23.66%)|43.5654 (30.30%)|
|40,40,44|rhythm|53.5|38.4221 (28.18%)|41.1689 (23.05%)|37.9253 (29.11%)|
|40,40,44|local_peak|405|289.5590 (28.50%)|310.8182 (23.25%)|286.2844 (29.31%)|
|40,40,44|representation|41|29.1364 (28.94%)|31.2157 (23.86%)|28.8048 (29.74%)|
|32,36,40|voltage|141|109.2533 (22.52%)|106.0691 (24.77%)|109.7020 (22.20%)|
|32,36,40|slope|62.5|48.2152 (22.86%)|46.9692 (24.85%)|48.4582 (22.47%)|
|32,36,40|rhythm|53.5|41.5186 (22.40%)|40.4171 (24.45%)|41.6578 (22.13%)|
|32,36,40|local_peak|405|315.9538 (21.99%)|307.0602 (24.18%)|316.9808 (21.73%)|
|32,36,40|representation|41|32.2986 (21.22%)|31.1863 (23.94%)|32.4561 (20.84%)|
|40,32,36|voltage|141|115.6235 (18.00%)|106.8913 (24.19%)|114.9322 (18.49%)|
|40,32,36|slope|62.5|51.2708 (17.97%)|47.4883 (24.02%)|51.0006 (18.40%)|
|40,32,36|rhythm|53.5|43.7839 (18.16%)|40.7209 (23.89%)|43.5157 (18.66%)|
|40,32,36|local_peak|405|332.6263 (17.87%)|308.2316 (23.89%)|330.3390 (18.43%)|
|40,32,36|representation|41|33.0973 (19.27%)|30.8388 (24.78%)|32.9440 (19.65%)|

## Integrity, reproducibility and resource gates

All 48 waveform hashes and all 30 unrounded scored values repeated within each suite. The two suites shared no waveform hashes. Every fresh-instrument replay matched at both epochs. All graded calls preserved the observed samples exactly, returned finite float32 arrays of shape [1,19,800], preserved inputs and kept the frozen model intact. The integrity checks are pass or fail. Amplitude is capped at 12 and per-lead absolute mean-square deviation at 2e-7. RSS and container peaks are in MiB. Wall seconds include the full test script. The internal runtime check is 560 seconds and the outer timeout is 600 seconds.

|Run|Checks|Reward|Peak amplitude|Power error|RSS|Cgroup peak|Wall seconds|Timeout factor|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|oracle-dev-1|45/45|1.0|4.1609|5.93e-09|583.82|679.91|87.041|6.89×|
|oracle-dev-2|45/45|1.0|4.1609|5.93e-09|585.51|680.70|93.124|6.44×|
|oracle-fresh-1|45/45|1.0|4.9902|6.79e-09|583.91|680.65|85.368|7.03×|
|oracle-fresh-2|45/45|1.0|4.9902|6.79e-09|585.63|682.23|92.709|6.47×|
|oracle-replay-1|40/40|1.0|3.9496|6.41e-09|584.95|680.36|87.041|6.89×|

## Wrong controls

Each private control ran through the same test entrypoint. The starter makes no submission. The standalone solver uses spectral interpolation with energy conservation. The static solver fits local timing and loading but omits the persistent common-average template. The Cauchy control adapts the independent robust joint solver with per-word weights. The alternating solver starts jointly and switches to alternating waveform and hardware refinement with additional iterations. The table reports every pass count and the five pooled errors in millionths. A dash means the starter did not produce waveforms.

|Control|Checks|Reward|Voltage|Slope|Rhythm|Peak|Representation|Seconds|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|nop|8/45|0.0|—|—|—|—|—|7.572|
|standalone_bypass|15/45|0.0|149481.448|45170.095|70707.733|444889.462|71625.162|21.614|
|decoupled_or_static|12/45|0.0|491703.285|216588.443|188627.793|1425419.676|120975.729|89.414|
|strong_cauchy_irls|14/45|0.0|491.536|215.67|193.603|1417.709|161.142|81.677|
|strong_competent_baseline|15/45|0.0|832.543|366.132|320.637|2398.215|250.096|125.630|

Every control returning waveforms exceeded all 30 quality limits. Both strong baselines also exceeded the period caps on all five metrics separately in all twelve periods. The strong alternating baseline passed every integrity and resource check. The joint Cauchy baseline also failed the unit-power check. Their failures stand independently of any additional integrity failures. The two strong solvers' per-recording errors follow in millionths.

|Solver|Widths|Voltage|Slope|Rhythm|Peak|Representation|
|---|---|---:|---:|---:|---:|---:|
|strong_cauchy_irls|36,40,32|489.284|215.396|191.053|1417.989|159.599|
|strong_cauchy_irls|40,40,44|351.823|153.248|140.366|1015.981|115.72|
|strong_cauchy_irls|32,36,40|645.669|282.865|255.182|1872.131|211.574|
|strong_cauchy_irls|40,32,36|479.369|211.17|187.811|1364.736|157.676|
|strong_competent_baseline|36,40,32|831.213|365.479|321.041|2390.909|253.089|
|strong_competent_baseline|40,40,44|752.383|330.682|290.443|2164.695|224.878|
|strong_competent_baseline|32,36,40|880.445|387.039|339.098|2532.775|268.907|
|strong_competent_baseline|40,32,36|866.13|381.328|331.966|2504.483|253.51|

## Stress probes

A separate Docker run used the old periodic 2-of-5 pattern, two 10-sample bursts per interval, independent 20-of-50 masks, legal ten-sample boundary crossings and a single lead with coalesced 16-sample bursts followed by seven regular epochs. Only the crossing case represents scored geometry. Each row reports the observed range of epoch voltage MAE, the largest absolute output and maximum per-lead power error. These short regressions check stability and state propagation. Their averages do not replace the recording scores.

|Probe|Epochs|Voltage range in millionths|Peak amplitude|Power error|
|---|---:|---:|---:|---:|
|periodic|2|97.039–109.103|3.4684|5.3e-09|
|two10|2|119.951–122.903|3.4685|4.07e-09|
|iid|2|115.758–119.131|3.4685|3.86e-09|
|cross10|2|104.473–121.698|3.4686|5.2e-09|
|merged16|8|95.442–147.349|3.5659|5.6e-09|

## Reproduction

The private `gate` script uses the authorized development tag on the ARM64 CPU base. Docker runs offline as root with two CPU equivalents, the performance-core affinity mask, a 3 GiB container cap and automatic container removal. From this authoring directory use `./gate oracle dev 1` or `./gate oracle fresh 1` after the image build. Controls take their table names as the first argument. Each receipt directory contains gate.log, reward.txt and results.json. The public inventory is in PUBLIC-HANDOFF.md. The full task lock, random seed map, workload, calibration evidence and independent numerical checks are in `r2/`. The blind replay uses `./gate oracle replay 1`. This verification ran the Docker test entrypoint directly. A new native Harbor run and a new blind solver trial are outside these receipts.
