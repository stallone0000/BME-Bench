# Role A repair and validation

The release runs the two required calibration stages on the supplied CPU image. The original independent verifier scores the repaired oracle 105/105 with reward 1.0 under the original limits. Its original review result was 87/105. The results below use the stricter release limits.

## What changed

The old diameter law imposed an absolute population scale on a weakly identified combination of fiber strength, time constant and width-dependent sweep offset. Both stages now have zero population penalties. Each preparation starts at its own median width and the median observed log dose per fiber after the width correction. No diameter law enters either stage. A fiber with no observations gets the geometric midpoint of the public rheobase bounds as a finite fallback.

The fit tracks the largest absolute drive site and assembles a joint Gauss–Newton system over field mixtures, log gains, log fiber parameters and sweep offsets. The sweep penalty falls to zero at iteration index 10. Each epoch still has exactly centered offsets up to rounding. Damping on increments stabilizes singular directions. The final residual weights use the median absolute deviation of finite residuals and decay rapidly for severe attribution errors. A centered two-parameter regression refits each fiber at the exact segmented peak and retains its time constant if pulse width gives no slope information.

A separate calibration batch (base 39172810) exposed a local minimum in the coupled drift regime. One session locked onto the wrong combination of banks. The fit now compares the current mixture with each pure bank partway through estimation. The comparison removes the median common offset per sweep and uses only observed calibration readings. This same pose check and the bounded gain projection are in the Huber control.

A separate stress batch exposed elevated common chronaxie uncertainty at high reading scatter. The initial repair passed all 105 checks but had 10.23% worst threshold and 10.63% worst false-priority headroom. The final fit estimates the profile direction for a common change in mean log chronaxie by solving the last normal system against the gradient of that mean. A second estimate uses a clipped covariance of centered sweep offsets with their sensitivity along that direction. This assumes no systematic dependence between sweep error and pulse width, which is a modeling choice. It does not prescribe a population mean, slope, scatter or offset variance. To limit the impact of that assumption, the correction is used only if its estimated standard error is at most twice the joint fit's. Inverse variance weights combine the two estimates before the conditional fiber refit. The ungated experiment increased miss-priority risk under combined drift. The additional gate avoids relying on imprecise covariance estimates. The earlier pose diagnostic and its correction are preserved as `repair/calibration.json` and `repair/pose.json`.

## Real execution and contract audit

For every preparation, the unchanged runner calls the upstream-derived taper and spatial derivatives along each curved path, calls the fitted field stage, recomputes segmented peaks, and passes those peaks to the fiber stage. Four displaced banks of 20 contacts are superposed before the peak across both pulse phases. The reduced dose model connects the field to recruitment on independent bipolar, guarded and distributed test stimuli. This is a sampled-field steering model. It makes no clinical efficacy claim and requires no full FEM or propagating axon simulation.

The published contract fixes the coordinate origin and orientation, bank and contact ordering, within-path arc length, smoothing and gradient boundaries, eligible nodes, drive floor, gain and mixture gauges, pulse polarity and reversal, ties, width and current units, and masking before scoring. Epochs have no interpolation or causal lag. The activation predicate precedes threshold clipping. Curve error uses the true branch mask and the specified zero-denominator rule. Each preparation has equal weight. Miss and false use separate priorities for the worst-regime checks.

The independent grader computes branch statistics separately. The private Docker cross-check compares those outputs with both the shipped branch module and the pinned upstream implementation. It also forms each waveform potential before taking derivatives as an independent ordering check. Its log follows.

~~~
Interface OK
Interface OK
zero truth loss, 14 rejection checks, pinned taper and branch outputs exact
independent potential-first peak max absolute difference 2.8421709430404007e-12
rheobase rescaling equivariant, no shift in pose, gain or chronaxie
missing epoch, missing fiber and drive floor checks passed
~~~

## Verification design

All reviewer fixtures and probes are retained. The verifier changes only the number of preparations per regime and its corresponding comment. The generator file changes only the ceilings. The independent reference physics, metric formulas, and shell entry point remain unchanged. Nine ceilings were tightened and pooled curve was retained. The audit compares the hidden generator outside that table byte for byte with the archived reviewer version, reverses the two replication-count edits before checking the verifier digest, checks the shell digest and checks the public table. The original limits and replay are in `repair/b-original/` and `repair/original.json`.

The original batch used base 20260700. Additional exploratory bases came from the first, last and middle eight hexadecimal digits of the pinned commit. With six preparations, two high errors under combined drift caused the middle-digit batch to exceed its provisional miss-priority limit (0.002199 against 0.002140). The earlier result remains in `repair/six/blind1.json`. These small samples also produced large variation in the maximum across 12 regimes. The release doubles replication in every regime, with the same generator and seed sequence. The audit checks every previously scored development preparation against the independent replay. The increase keeps all 72 original preparations and adds 72 new ones without changing any observation or score. The oracle was frozen before this change.

The final independent batch uses base 676799153, the first eight hexadecimal digits of the SHA-256 of the seed specification. The first run followed the release digest record. The harness changes only the default generator seed in an ephemeral copy for this run, keeping the two original interface probes. Neither solver stage sees seed or regime identifiers.

## Continuous results

Each cell gives error and percentage headroom computed as 100 × (1 − error / limit). Comparisons use the full values. Worst miss and false refer to priority risks.

| Metric | Reviewer cap | Release cap | Development | Independent |
|---|---:|---:|---:|---:|
| drive_pooled | 0.00625 | 0.003600 | 0.00295248 (17.987%) | 0.00288619 (19.828%) |
| drive_worst | 0.00785 | 0.004300 | 0.00360997 (16.047%) | 0.00357726 (16.808%) |
| threshold_pooled | 0.01160 | 0.011100 | 0.00905713 (18.404%) | 0.00874832 (21.186%) |
| threshold_worst | 0.01410 | 0.013500 | 0.01028280 (23.831%) | 0.01293473 (4.187%) |
| miss_pooled | 0.00198 | 0.001930 | 0.00163530 (15.269%) | 0.00149945 (22.308%) |
| miss_worst | 0.00255 | 0.002190 | 0.00166625 (23.915%) | 0.00175209 (19.996%) |
| false_pooled | 0.00131 | 0.001200 | 0.00096775 (19.355%) | 0.00097737 (18.552%) |
| false_worst | 0.00193 | 0.001790 | 0.00136162 (23.932%) | 0.00169900 (5.084%) |
| curve_pooled | 0.01125 | 0.011250 | 0.00947693 (15.761%) | 0.00911213 (19.003%) |
| curve_worst | 0.01425 | 0.013150 | 0.01027496 (21.863%) | 0.01077603 (18.053%) |

The following margins fall outside the 15%–24% authoring target. Independent threshold_worst (4.187%), Independent false_worst (5.084%).

The combined drift regime set both narrowest independent margins. All five pooled axes met the target on both suites. A single fixed limit cannot place both measured worst scores in the target interval for either exception. For a measured error x, the required interval is [x/0.85, x/0.76]. The two intervals below are disjoint in each row. The limits remain as locked before evaluating the independent batch.

| Worst score | Development cap interval | Independent cap interval |
|---|---:|---:|
| threshold_worst | [0.0120974, 0.0135300] | [0.0152173, 0.0170194] |
| false_worst | [0.0016019, 0.0017916] | [0.0019988, 0.0022355] |

## Additional sensitivity checks

These exploratory batches informed calibration. Each result combines two independent six-preparation runs of the final oracle, with the second base advanced by 6 × 37. Scores are recomputed from the full-precision regime means under release limits. They illustrate seed variation and are separate from the held-out result.

| Base | Reward | Pooled margin range | Worst margin range |
|---|---:|---:|---:|
| 3916638365 | 1.0 | 19.37% to 24.98% | 21.73% to 27.31% |
| 2435496864 | 1.0 | 19.01% to 21.49% | 10.02% to 23.97% |
| 4137277902 | 1.0 | 16.09% to 19.95% | 7.13% to 20.42% |

## Discrete checks and resources

Each final oracle run passed 9 interface and execution-path checks, 2 execution and resource checks, 144 preparation checks, 12 regime checks and 10 numerical limits. Repeated runs give identical unrounded aggregate and per-regime values. Docker ran offline on ARM64 under a 3 GiB memory and swap cap, two CPUs and two-thread library settings. The joint solve scopes BLAS to one thread. The verifier timeout is 600 seconds.

| Docker run | Pass / total | Reward | Seconds | Timeout factor | Peak cgroup MiB |
|---|---:|---:|---:|---:|---:|
| dev1 | 177 / 177 | 1.0 | 77.047 | 7.8× | 1301.3 |
| dev2 | 177 / 177 | 1.0 | 73.638 | 8.1× | 1302.1 |
| holdout1 | 177 / 177 | 1.0 | 84.927 | 7.1× | 1300.1 |
| holdout2 | 177 / 177 | 1.0 | 73.191 | 8.2× | 1302.5 |
| nop | 3 / 28 | 0.0 | 6.507 | 92.2× | 1231.8 |
| standalone_bypass | 2 / 28 | 0.0 | 5.725 | 104.8× | 1224.0 |
| decoupled_or_static | 155 / 177 | 0.0 | 18.093 | 33.2× | 1273.6 |
| strong_competent_baseline | 163 / 177 | 0.0 | 95.956 | 6.3× | 1301.6 |

## Control discrimination

The untouched starter raises at the first missing function. The standalone estimator bypasses the runner and fails the runner digest. The static control assumes equal bank weights and unit gains, then fits a width grid by absolute residuals. The strong control uses the same study initialization, joint field and fiber Jacobian, pose comparison, zero-sum projection and final conditional fit with 26 joint iterations and MAD-scaled Huber weights at 1.345. It has no diameter anchor or permanent offset shrinkage. Both numerical controls pass all 144 output checks. The Huber control violates at least one regime limit in 4 regimes and at least two in 4 regimes.

| Metric | Static | Huber | Limit |
|---|---:|---:|---:|
| drive_pooled | 0.36180832 | 0.00371138 | 0.003600 |
| drive_worst | 0.47539311 | 0.00469993 | 0.004300 |
| threshold_pooled | 0.45496375 | 0.01400988 | 0.011100 |
| threshold_worst | 0.58866229 | 0.02076953 | 0.013500 |
| miss_pooled | 0.08094632 | 0.00261407 | 0.001930 |
| miss_worst | 0.08791765 | 0.00345672 | 0.002190 |
| false_pooled | 0.04329911 | 0.00152715 | 0.001200 |
| false_worst | 0.07477597 | 0.00292015 | 0.001790 |
| curve_pooled | 0.10255755 | 0.01192886 | 0.011250 |
| curve_worst | 0.13850038 | 0.01513387 | 0.013150 |

The next table gives unrounded-comparison outcomes for the strong control. Values shown are rounded for display.

| Regime | Drive | Threshold | Miss risk | False risk | Curve | Exceeded |
|---|---:|---:|---:|---:|---:|---|
| nominal_balanced | 0.0026092 | 0.0103775 | 0.0015981 | 0.0013815 | 0.0102994 | none |
| large_displacement_mix | 0.0031587 | 0.0122748 | 0.0019545 | 0.0016333 | 0.0112575 | none |
| extreme_contact_coupling | 0.0033957 | 0.0104885 | 0.0016125 | 0.0014084 | 0.0103124 | none |
| heavy_sweep_offsets | 0.0034488 | 0.0126184 | 0.0020063 | 0.0016839 | 0.0111985 | none |
| high_directional_spike_errors | 0.0042260 | 0.0189567 | 0.0031336 | 0.0025930 | 0.0142392 | threshold, miss, false, curve |
| asymmetric_crosstalk_bursts | 0.0045439 | 0.0207695 | 0.0034567 | 0.0029201 | 0.0151339 | drive, threshold, miss, false, curve |
| heavy_missing_and_epoch_gaps | 0.0035749 | 0.0128054 | 0.0021012 | 0.0017142 | 0.0113118 | none |
| width_extrapolation_stress | 0.0032181 | 0.0113358 | 0.0017293 | 0.0015033 | 0.0108834 | none |
| curved_interleaved_branches | 0.0033214 | 0.0128114 | 0.0019228 | 0.0017382 | 0.0110692 | none |
| wide_diameter_chronaxie_spread | 0.0037600 | 0.0126312 | 0.0020784 | 0.0017069 | 0.0117030 | none |
| coupled_drift_and_outliers | 0.0046999 | 0.0179638 | 0.0029299 | 0.0023597 | 0.0131295 | drive, threshold, miss, false |
| high_scatter_low_snr | 0.0045798 | 0.0150856 | 0.0024976 | 0.0020309 | 0.0126088 | drive, threshold, miss, false |

## Reproduction

Build the environment using the required dev tag, then run `check.sh` in this directory. Use `./run.sh oracle dev1` and repeat with dev2. Supply the numeric base as a third argument for holdout1 and holdout2 using the value in `repair/independent-seed.txt`. For each private control use its directory name as both arguments. The harness stores complete verifier JSON and cgroup readings in `repair/`. Run `python3 -B audit.py` to check consistency and `python3 -B handoff.py` to validate the public manifest in the Harbor environment. The historical Role B report records the original Harbor result. These repair measurements use the Docker test entry point directly.
