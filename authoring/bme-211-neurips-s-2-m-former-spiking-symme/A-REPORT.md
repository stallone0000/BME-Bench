# Role A verification

## Scope and integration

CPU inference is sufficient on the shared ARM64 neuro-signal base. The seed's suggested GPU slot is unused. No external packages, data, learned weights, human EEG, training runs or services. See PROVENANCE.md for the exact source crosswalk and redistribution caveat. There was no B or C report on entry.

This is a receiver and uncertainty-propagation extension of the dual-branch decoder. A 24-second 128 Hz phantom has 64 voltage channels, eight time-varying lateral and background cortical components, a bursty frontal field and common 50 Hz interference. Independent cap layouts, moving attention, packet jitter, sensor losses, impedance changes and partial electrolyte bridges separate the twelve profiles. Each recording has 96 packets per bank and 45 scored one-second half-overlap windows. The clinical motivation is contact monitoring before auditory decoding. The simulator and numerical limits are engineering tests, with no patient safety or diagnostic claim.

The fixed portion of circuit.py carries the upstream membrane charge, channel coactivity kernel, gated projections, parallel scale shuffle, guidance pool and two-pass forward graph. Standard torch layers implement the inference-only wrappers. The receiver methods live inside that same DualBlock. A fresh process invokes both for every recording. The evaluator fingerprints the instrument and driver before calling the candidate, validates array size, type, finiteness, amplitude and centering, and replays all nine histories on its own frozen block. A separate executable never supplies answers. This is ordinary same-container Harbor verification, without a hostile-code security sandbox.

Mechanical coupling experiment on development recording 1, from `./coupling`. Keeping the spatial input fixed while scaling only the spectral montage by 0.15 produced the following measurements.

```
mlp1 gate pulse fraction 0.12227758020162582
mlp2 gate pulse fraction 0.2309480607509613
fixed spatial spike differences 0
spatial fused triplets changed by spectral perturbation 26868
repeat max discrepancy 0.0
```

The oracle aligns banks in a regularized source basis, alternates likelihood-based packet clock corrections with eight-state contact smoothing, and solves a time-varying banded second-order Gaussian inverse problem. It temporarily limits ocular evidence to avoid confusing frontal bursts with changes in contact. Transposed triangular solves produce correlated antithetic paths. The temporal mean alone loses the distribution needed at threshold crossings. Overcalling bad electrodes raises F, while undercalling them raises M. Excessive smoothing or excessive spread degrades the entropy, event and fused predictions.

## Calibration and determinism

The first two-state prototype left less than 6% separation against local temporal weighting. The final model includes persistent spatial bridges and contact monitoring. The static and strong controls face the same interface and limits. Single-record preliminary draws (71904317 and 88470136) passed, but the largest missed-contact loss varied enough to miss the 15% margin. The final design averages two independent recordings per regime and scales the individual M ceiling by the fourth root of the refresh rate relative to 0.02. The two development seeds are 218363 and 71904317. A subsequent paired draw (59120873 and 130806827) initially failed spectral fidelity on a blink. The oracle now temporarily shrinks fast innovations during the ocular burst and accounts for uncertainty in the spatial transfer of each contact. No limits were changed for the fix. The fresh independent test uses 4062140 and 75748094. Each pair is generated in one verifier run. Clean held-out draws change all random innovations, electrode layouts, timing and contact realizations. Thresholds are inclusive. Headroom is 100 times (limit minus loss) divided by limit. Individual headroom uses the largest loss in each column across the twelve regimes. In the individual cap and max rows only, M is expressed as M/r as defined by the contract. Control tables show raw M. Percentages below use unrounded measurements.

The previously failing pair now passes, with regime 3 entropy error 0.0006291669 versus 0.001732396 before the change. That additional regression run is outside the two final evaluation pairs. Its worst entropy margin was 11.28%, with pooled M and E margins of 24.99% and 24.60%. This illustrates residual between-draw variability. Independent small-array checks in ./check_math gave a maximum dense normal equation residual of 1.78e-15 and maximum contact posterior difference of 3.33e-16 against exhaustive enumeration.

| Suite | F | M | C | E | S | U |
|---|---:|---:|---:|---:|---:|---:|
| Pooled caps | 0.0495 | 0.036 | 0.01835 | 0.000808 | 0.041 | 0.077 |
| Individual caps | 0.0805 | 0.0615 | 0.0256 | 0.00109 | 0.047 | 0.094 |
| Dev 218363 mean | 0.03906187 | 0.02771218 | 0.01455533 | 0.0006245431 | 0.03265764 | 0.06106564 |
| Dev 218363 mean margin | 21.09% | 23.02% | 20.68% | 22.71% | 20.35% | 20.69% |
| Dev 218363 max | 0.06719282 | 0.04729301 | 0.02018522 | 0.0008455768 | 0.03736776 | 0.07562981 |
| Dev 218363 max margin | 16.53% | 23.10% | 21.15% | 22.42% | 20.49% | 19.54% |
| Independent 4062140 mean | 0.04009079 | 0.02782881 | 0.01512188 | 0.0006143178 | 0.03327383 | 0.06244366 |
| Independent 4062140 mean margin | 19.01% | 22.70% | 17.59% | 23.97% | 18.84% | 18.90% |
| Independent 4062140 max | 0.06819847 | 0.04863249 | 0.02048142 | 0.000925163 | 0.03666988 | 0.07583265 |
| Independent 4062140 max margin | 15.28% | 20.92% | 19.99% | 15.12% | 21.98% | 19.33% |

Within each suite the two runs match exactly in all 72 regime cells. Cgroup memory.peak includes the receiver and grader. GPU use is zero. Each run meets the discrete requirements of 24/24 valid outputs, eight centered paths, two receiver methods, all 72 regime locks and all six pooled locks. Hard constraints have no percentage relaxation.

| Clean run | Reward | Grader seconds | Timeout ratio | Peak MiB |
|---|---:|---:|---:|---:|
| Dev 218363 run 1 | 1.0 | 26.596 | 22.6× | 996.0 |
| Dev 218363 run 2 | 1.0 | 24.248 | 24.7× | 1002.4 |
| Independent 4062140 run 1 | 1.0 | 23.363 | 25.7× | 1003.6 |
| Independent 4062140 run 2 | 1.0 | 20.847 | 28.8× | 998.4 |

## Negative controls

| Control | Reward | Result |
|---|---:|---|
| nop | 0.0 | Unmodified class raises at restore. |
| standalone_bypass | 0.0 | A separate pseudoinverse solves its calibration check. The required method is still absent. |
| decoupled_or_static | 0.0 | Static mean-field, dropout-aware spatial ridge with prior contact reporting and a point prediction. Pooled failures FMCESU. 12/12 regimes exceed individual bounds. |
| strong_competent_baseline | 0.0 | Calibrated mixture, 23-sample robust local likelihood, packet alignment and joint clock refinement, full banded dynamic inverse, correlated posterior ensemble. Pooled failures FM. 9/12 regimes exceed individual bounds. |

**6 regimes exceed at least two individual bounds for the strong baseline.** The logs retain full precision. A-STATUS counts regimes failing at least two axes. These controls establish discrimination only for the tested methods. No frontier-agent solve rate was measured.

### decoupled_or_static

| Regime | F | M | C | E | S | U | Missed individual limits |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.364816 | 0.156816 | 0.3775574 | 0.05052508 | 0.1596897 | 0.6469909 | FMCESU |
| 1 | 0.456976 | 0.104976 | 0.3864753 | 0.05538806 | 0.1657606 | 0.6466296 | FMCESU |
| 2 | 0.481636 | 0.093636 | 0.3960423 | 0.06237134 | 0.1674588 | 0.7094456 | FMCESU |
| 3 | 0.4096 | 0.1296 | 0.4986199 | 0.05885023 | 0.1774957 | 0.7646876 | FMCESU |
| 4 | 0.386884 | 0.142884 | 0.4170265 | 0.05326194 | 0.1720432 | 0.7083616 | FMCESU |
| 5 | 0.425104 | 0.121104 | 0.322815 | 0.05228512 | 0.1528483 | 0.5810946 | FMCESU |
| 6 | 0.49 | 0.09 | 0.4961833 | 0.04671479 | 0.1841851 | 0.7627744 | FMCESU |
| 7 | 0.465124 | 0.101124 | 0.4405603 | 0.05422083 | 0.1733507 | 0.7316405 | FMCESU |
| 8 | 0.379456 | 0.147456 | 0.425043 | 0.06011734 | 0.1687961 | 0.6688161 | FMCESU |
| 9 | 0.4489 | 0.1089 | 0.3530498 | 0.05371893 | 0.1568576 | 0.6108215 | FMCESU |
| 10 | 0.506944 | 0.082944 | 0.416663 | 0.05402728 | 0.169439 | 0.7345456 | FMCESU |
| 11 | 0.440896 | 0.112896 | 0.4163122 | 0.05399379 | 0.170364 | 0.6659424 | FMCESU |
| Pooled | 0.438028 | 0.116028 | 0.4121957 | 0.05462289 | 0.1681907 | 0.6859792 | |

### strong_competent_baseline

| Regime | F | M | C | E | S | U | Missed individual limits |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.07060628 | 0.05596335 | 0.01324842 | 0.0005800321 | 0.03156738 | 0.05880433 | pass |
| 1 | 0.09793898 | 0.05760458 | 0.01897269 | 0.0007972744 | 0.03643015 | 0.07351657 | FM |
| 2 | 0.06187761 | 0.03212836 | 0.01187851 | 0.0005607809 | 0.03080334 | 0.05449026 | pass |
| 3 | 0.1134199 | 0.07460554 | 0.01685937 | 0.0008405985 | 0.03383026 | 0.06714481 | FM |
| 4 | 0.09507852 | 0.06799082 | 0.0173937 | 0.0008822747 | 0.0344908 | 0.06984445 | FM |
| 5 | 0.09179551 | 0.05395706 | 0.01544176 | 0.0008210447 | 0.03269386 | 0.06518843 | F |
| 6 | 0.1144469 | 0.06261973 | 0.02178333 | 0.00100395 | 0.03859456 | 0.08022106 | FM |
| 7 | 0.1033188 | 0.0509748 | 0.01549746 | 0.0007142748 | 0.03285065 | 0.06339923 | F |
| 8 | 0.1170318 | 0.09158145 | 0.01972599 | 0.0009024513 | 0.03627476 | 0.07303095 | FM |
| 9 | 0.07738213 | 0.04291559 | 0.01269916 | 0.0009604638 | 0.03000251 | 0.05809944 | pass |
| 10 | 0.09353538 | 0.04749012 | 0.01558077 | 0.0007770225 | 0.0332122 | 0.06286754 | F |
| 11 | 0.1185546 | 0.06979705 | 0.01921409 | 0.0008248877 | 0.03623229 | 0.07353236 | FM |
| Pooled | 0.09624887 | 0.05896904 | 0.0165246 | 0.0008054213 | 0.03391523 | 0.06667829 | |

### Additional ablation

Keeping the full reference mean and contact estimator but repeating the mean eight times gives reward 0.0. Pooled event loss is 0.04625583 and fusion loss is 0.07736139. This isolates the effect of the spike uncertainty requirement. This extra ablation is outside the four required controls.

## Reproduction

From this directory, use `./run build`, `./run oracle`, `./run oracle 4062140` and `./run NAME` for each control. The run script pins the specified tag, disables networking, sets two CPUs, caps memory at 3 GiB and sets each BLAS and torch thread variable to two. Development runs invoke tests/test.sh. Stress runs use the same grade function with only the seed changed. Benchmark runs use the default development seed. Remove the temporary image after reproducing. No full Harbor agent trial was performed.

The contract fixes both clock origins and signs, duplicate and missing observations, initialization, units, all arrays, terminal guards, window order, tie behavior, exact pooling and hard gates. Only the tiny interface smoke fixture is public. PUBLIC-HANDOFF.md records the anonymity audit and public digests.
