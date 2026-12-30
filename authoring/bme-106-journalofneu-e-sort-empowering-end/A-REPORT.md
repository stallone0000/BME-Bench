# Role A repair verification

Native Harbor 0.28.0 awarded 1.0 with zero exceptions. Two clean offline ARM64 Docker runs and Harbor agreed on every frozen case, sum and metric. Only solution/readout changed inside the task. All five verifier hashes and all ten public hashes remain unchanged.

## System and repair

The fixed upstream temporal and spatial network scans 60-sample windows at 32 kHz. The triangular filter and adjacent comparisons select clips for six target neurons on 16 contacts. The submitted calibration uses robust averages and a regularized spatial and temporal source fit. The fitted waveforms are both scored and used for noise whitening, local drift inference and iterative subtraction of overlapping spikes. The fixed decoder merges repeated slots and applies triangular peak detection again. The scorer checks immutable prefixes, source weights and utilities, runs two unprivileged workers and scores only integrated outputs. See PROVENANCE.md for the source mapping. The offline training replay reproduced source.json byte for byte.

The old gate required both signs. It also fitted only the largest pulse per clip. The repair checks local extrema of absolute array median and compares each excursion with background noise and across-contact spread. A nearby opposite lobe remains additional evidence in noise. Local regression fits contact gains per pulse before whitening and drift estimation. This avoids treating a large localized spike as a shared transient solely on amplitude. The private pulse regression covers both signs, two separate pulses, a biphasic waveform and spatially localized signals. It and the public smoke passed.

Frozen sessions cover sparse calibration, common and differential motion, collisions, electrical transients and changing noise, with two independent sessions per family. Before repair 1,547 false positives caused all 13 locks to fail. After repair there were 49 false positives, 4,421 matches out of 4,440 true events, 1,196 matches among 1,211 overlap members and 574 samples of absolute timing error. All 12 sessions and the pooled lock passed. Schema, finiteness, module integrity and same-unit gaps of at least 32 samples are binary requirements with zero violations allowed and zero observed.

## Quantitative checks

Margins use 100 × (1 − error / cap). Worst means the highest individual session error. The two suites are reported independently. Only the frozen suite determines the Harbor reward.

### Frozen independent suite

| Axis | Pooled | Cap | Margin | Worst | Cap | Margin |
|---|---:|---:|---:|---:|---:|---:|
| waveform | 0.05295650 | 0.13 | 59.26% | 0.07344869 | 0.17 | 56.79% |
| miss | 0.00427928 | 0.0595 | 92.81% | 0.00833333 | 0.124 | 93.28% |
| false_discovery | 0.01096197 | 0.0165 | 33.56% | 0.03243243 | 0.04 | 18.92% |
| overlap_miss | 0.01238646 | 0.093 | 86.68% | 0.02469136 | 0.188 | 86.87% |
| time | 0.12983488 | 0.54 | 75.96% | 0.17877095 | 0.65 | 72.50% |
| event_set | 0.01514814 | 0.0745 | 79.67% | 0.03763441 | 0.133 | 71.70% |

### Original private calibration suite

| Axis | Pooled | Cap | Margin | Worst | Cap | Margin |
|---|---:|---:|---:|---:|---:|---:|
| waveform | 0.10702590 | 0.13 | 17.67% | 0.13947250 | 0.17 | 17.96% |
| miss | 0.04844525 | 0.0595 | 18.58% | 0.10164835 | 0.124 | 18.03% |
| false_discovery | 0.01239476 | 0.0165 | 24.88% | 0.03278689 | 0.04 | 18.03% |
| overlap_miss | 0.07593308 | 0.093 | 18.35% | 0.15463918 | 0.188 | 17.75% |
| time | 0.44683874 | 0.54 | 17.25% | 0.53370787 | 0.65 | 17.89% |
| event_set | 0.05967491 | 0.0745 | 19.90% | 0.10899183 | 0.133 | 18.05% |

Five pooled axes and all six worst-session axes are within 15–24% on the original calibration suite. On the frozen suite only worst-session false discovery is in that band. The other margins exceed 28%. Preserving the frozen verifier and published limits precludes recalibrating them here. No intentional performance reduction was applied.

## Docker controls and resource use

Run ./run.sh build nop standalone_bypass decoupled_or_static strong_competent_baseline oracle1 oracle2 from this directory. For the original calibration replay use suite="$PWD/pre-blind-tests" ./run.sh oraclecal1 oraclecal2. Each invocation copies the mounted test files into a disposable container directory so the judge can restrict access. Containers use two CPUs, no network, no GPU, 3 GiB and automatic removal.

| Run | Reward | Passed / total | Failed sessions | Sessions failing ≥2 axes | Seconds | Cgroup peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 0/13 | 12 | pre-score | 1.988 | 997601280 |
| standalone_bypass | 0.0 | 0/13 | 12 | pre-score | 1.894 | 997593088 |
| decoupled_or_static | 0.0 | 0/13 | 12 | 12 | 5.253 | 1115865088 |
| strong_competent_baseline | 0.0 | 0/13 | 12 | 7 | 15.504 | 1164795904 |
| oracle1 | 1.0 | 13/13 | 0 | 0 | 6.263 | 1174294528 |
| oracle2 | 1.0 | 13/13 | 0 | 0 | 6.816 | 1173798912 |
| oraclecal1 | 1.0 | 13/13 | 0 | 0 | 6.680 | 1439256576 |
| oraclecal2 | 1.0 | 13/13 | 0 | 0 | 7.219 | 1442922496 |

Native verifier time was 7.142 s with 1,622,820 KiB sampled peak. The 600 s outer timeout gives 84.0× native headroom. Full case data are in the named logs and harbor/repair.

The starter and independently exercised standalone sorter leave calibration unimplemented. The static control uses smoothed averages and one matched event per clip. The strong control uses robust low-rank calibration, polarity-independent common median subtraction, channel repair, whitening, interpolated motion estimates, regularized residual pursuit and refractory suppression. It fails false discovery in all sessions and event set error in seven, spanning five physical families. Session IDs are zero based.

| Axis | Static pooled | Strong pooled | Strong failed session IDs |
|---|---:|---:|---|
| waveform | 0.21063967 | 0.11990511 | none |
| miss | 0.15225225 | 0.01734234 | none |
| false_discovery | 0.1029552 | 0.14984412 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 |
| overlap_miss | 0.5136251 | 0.03468208 | none |
| time | 0.19527099 | 0.19000688 | none |
| event_set | 0.227422 | 0.16241121 | 0, 3, 5, 6, 7, 8, 9 |
