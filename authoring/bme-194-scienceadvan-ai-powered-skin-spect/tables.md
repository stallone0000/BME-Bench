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
