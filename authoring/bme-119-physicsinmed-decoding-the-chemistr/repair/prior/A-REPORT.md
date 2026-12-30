# Role A repair verification

The frozen Role B generator and the reference implementation were retained. The original limits left 70–87% headroom and admitted the independent control. The new pooled and individual error budgets use roughly 1.23 times the corresponding reference errors. The public contract now quantifies detector noise and missingness. No seeds, records, physical parameters or consistency tolerances changed. Temporary NPZ files use a writable temporary directory so /tests can stay read-only.

## System and evidence

Twelve measured and target cell pairs receive the same 30 Gy train within each pair. Mixing, persistence, missing gates, correlated bursts and drift obscure the dose modulation. The inferred sequence drives oxygen depletion, dynamic acidity and peroxide kinetics in a different initial oxygen environment. Gross consumption and recombination distinguish compensating reaction flows even when net concentrations agree. This is pure-water simulation without a clinical outcome claim.

The hash-checked bench.py calls UnitCell.reconstruct, the preserved chunk builder, the dose-rate and LET source, advance and the mass-action kernel for boundary speeds. The verifier checks the chunk syntax trees and five immutable files. A separate executable alone leaves both required calls unimplemented. PROVENANCE.md maps the retained upstream functions. The oracle derives a quadratic operator from the actual rate and derivative routines, propagates pulse sensitivities, jointly fits swept modulation and detector errors, then integrates 15 species and three pathway increments. The grader independently propagates each estimate and the truth with the 73-channel kernel. It uses LSODA through 50 ms and Radau for longer spans.

The upstream fixture comparison in golden.log covers six single-pulse cases. Final oxygen and peroxide deviations were below 2.7e-6 µM and minimum pH deviations below 3.3e-7. validate.py checked time, dose, charge and all 12 target truths in Docker. Against all-Radau replay, maximum absolute differences for state, increment and transformed speed were [4.14141832e-10 6.84332591e-11 5.24832511e-07].

## Accuracy

Each cell shows pooled / worst record RMS. Headroom is 100 × (limit − error) / limit.

| Axis | Oracle | Limits | Headroom | Static | A strong | B strong |
|---|---:|---:|---:|---:|---:|---:|
| Pulse | 0.0063324857 / 0.008142070725 | 0.0078 / 0.01 | 18.81% / 18.58% | 0.2004762383 / 0.2408819128 | 0.01360609022 / 0.02688551162 | 0.01455822921 / 0.02622375578 |
| Peroxide | 0.0003876102153 / 0.0006575032882 | 0.00048 / 0.00081 | 19.25% / 18.83% | 0.0378775014 / 0.07070999898 | 0.0006642379912 / 0.001560533271 | 0.0006826471958 / 0.001560352154 |
| Oxygen | 0.0002575762116 / 0.0004498331312 | 0.00032 / 0.00055 | 19.51% / 18.21% | 0.01661074222 / 0.03069672605 | 0.0004395842108 / 0.0009207213963 | 0.0004540819831 / 0.0009122816919 |
| Acidity | 0.0004254973538 / 0.0007486188802 | 0.00052 / 0.00092 | 18.17% / 18.63% | 0.01505275596 / 0.02377372741 | 0.0006388902164 / 0.001028356254 | 0.0006924194501 / 0.001177107607 |
| Turnover | 0.005688035104 / 0.00810869816 | 0.007 / 0.01 | 18.74% / 18.91% | 0.2048309469 / 0.2876287568 | 0.01288482287 / 0.0289912674 | 0.01352604352 / 0.02832776985 |
| Rate | 0.004548700625 / 0.006393912136 | 0.0056 / 0.0079 | 18.77% / 19.06% | 0.1464231235 / 0.1734981983 | 0.009496039803 / 0.01846921952 | 0.01016936683 / 0.01800478569 |

Both runs passed integrity, interface, finite shape, positivity, dose corridor and total dose checks in 12/12 records. Numerical consistency is a separate hard requirement.

| Maximum discrepancy | Oracle | Tolerance | Headroom |
|---|---:|---:|---:|
| State (µM) | 1.295462848e-09 | 2e-06 | 99.9352% |
| Increment (µM) | 6.150531473e-11 | 2e-06 | 99.9969% |
| Transformed speed | 1.161865711e-06 | 0.0002 | 99.4191% |

## Docker verification

Built bmebench-a-bme-119-physicsinmed-decoding-the-chemistr:dev on ARM64 with the authorized CPU base. run-docker.sh uses fresh auto-removed offline containers with two CPUs, 3 GiB memory and no extra swap. The two consecutive oracle runs had identical record scores and consistency errors. Timeout margin was 11.97×. Times include verifier physics. Peaks use cgroup memory.peak.

| Run | Reward | Pooled axes failed | Records failed | Records failing ≥2 axes | Families failed | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle1 | 1.0 | 0 | 0 | 0 | 0 | 49.237 | 109158400 |
| oracle2 | 1.0 | 0 | 0 | 0 | 0 | 50.131 | 108978176 |
| nop | 0.0 | unscored | 12 | unscored | 6 | 15.875 | 100294656 |
| standalone_bypass | 0.0 | unscored | 12 | unscored | 6 | 17.037 | 100515840 |
| decoupled_or_static | 0.0 | 6 | 12 | 12 | 6 | 44.884 | 106967040 |
| strong_competent_baseline | 0.0 | 6 | 7 | 6 | 5 | 49.385 | 108691456 |
| independent_strong | 0.0 | 6 | 8 | 6 | 6 | 101.774 | 108969984 |

The untouched starter and the independent predict.py both leave the required driver calls unresolved. When explicitly invoked outside grading, the standalone implementation clears all accuracy and consistency bounds on these same records (check_bypass.py and independent.log). Static applies the nominal train with full chemistry. A strong fits drift, detector lag, individual dose deviations and a continuously refined carrier with quadrature slopes. B strong is the unmodified independent six-iteration robust Gauss–Newton control, copied into a-controls/independent_strong. Both complete physical replay. The status records the smaller count of records failing at least two axes across the two controls. Individual logs include per-record scores.

| ID | Family | O₂ measured → target (µM) | pH | LET | A strong failures | B strong failures |
|---|---|---:|---:|---:|---|---|
| 0 | flash | 273 → 18 | 6.8 | 0.2 | Pulse | Pulse |
| 1 | flash | 40 → 273 | 7.2 | 1.9 | Pulse, Oxygen | Pulse, Oxygen, Turnover, Rate |
| 2 | depletion | 22 → 0.45 | 7.0 | 0.45 | none | none |
| 3 | depletion | 100 → 1.6 | 6.65 | 1.3 | Pulse, Rate | Pulse, Rate |
| 4 | alkaline | 190 → 6 | 7.6 | 0.8 | none | Acidity |
| 5 | alkaline | 12 → 140 | 7.48 | 1.1 | none | none |
| 6 | acidic | 65 → 4 | 6.4 | 1.85 | Pulse, Peroxide, Oxygen, Turnover, Rate | Pulse, Peroxide, Oxygen, Turnover, Rate |
| 7 | acidic | 240 → 0 | 6.5 | 0.33 | Pulse, Acidity, Rate | Pulse, Acidity, Turnover, Rate |
| 8 | fractionated | 32 → 50 | 7.1 | 0.6 | Pulse, Oxygen, Turnover, Rate | Pulse, Turnover, Rate |
| 9 | fractionated | 165 → 9 | 6.85 | 1.6 | none | none |
| 10 | mixed | 85 → 25 | 7.32 | 1.2 | none | none |
| 11 | mixed | 145 → 2.2 | 6.96 | 0.7 | Pulse, Peroxide, Turnover, Rate | Pulse, Peroxide, Turnover, Rate |
