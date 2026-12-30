## Native Harbor and controls

| Run | Pass | Fail | Reward | Verifier seconds |
|---|---:|---:|---:|---:|
| oracle | 91 | 0 | 1.0 | 60.678614 |
| nop | 1 | 90 | 0.0 | 8.879932 |
| bypass | 0 | 1 | 0.0 | 0.003332 |
| static | 13 | 78 | 0.0 | 21.350346 |
| archived | 13 | 78 | 0.0 | 55.748202 |
| cauchy | 27 | 64 | 0.0 | 78.104130 |
| joint-fixed | 65 | 26 | 0.0 | 94.768436 |

Both Harbor 0.28.0 Docker trials completed with zero exceptions. The 600 s allowance is 9.89 times the oracle verifier interval. Native rows use Harbor timestamps. Other rows use grader elapsed time. The bypass stopped at the first digest failure.

## Quantitative comparison

| Axis | Gate | Ceiling | Oracle | Margin | Joint | Cauchy | Exact calibration and clock |
|---|---|---:|---:|---:|---:|---:|---:|
| tissue | mean | 0.0171 | 0.0119139643802 | 30.328% | 0.011935322631 | 0.0262106969624 | 0.011998 |
| tissue | worst | 0.02235 | 0.0133756570443 | 40.154% | 0.0137255311027 | 0.0408663922327 | 0.013076 |
| interface | mean | 0.00425 | 0.00300231079631 | 29.357% | 0.00320024670046 | 0.0146585971353 | 0.0029995 |
| interface | worst | 0.00547 | 0.003276022553 | 40.109% | 0.00476775189572 | 0.0296574169283 | 0.003269 |
| linear | mean | 0.00141 | 0.000499165042723 | 64.598% | 0.133903801815 | 0.209106341541 | 0.000497640321984 |
| linear | worst | 0.00219 | 0.000604227519117 | 72.410% | 0.23980613539 | 0.22211778486 | 0.000604132094377 |
| moment | mean | 0.00181 | 0.000526163265515 | 70.930% | 0.131883161827 | 0.208408954421 | 0.000523485884198 |
| moment | worst | 0.00256 | 0.000726931606761 | 71.604% | 0.243525372489 | 0.234010495058 | 0.000731196934064 |
| marker | mean | 0.00478 | 0.00331725100767 | 30.601% | 0.00337065945642 | 0.0111939159862 | 0.00329068800863 |
| marker | worst | 0.0064 | 0.00521672483415 | 18.489% | 0.00529262814401 | 0.0171675109781 | 0.00493282428883 |
| deformation | mean | 0.0117 | 0.00524790046696 | 55.146% | 0.00525849958247 | 0.0158264266257 | 0.00520920695573 |
| deformation | worst | 0.01725 | 0.00704408469727 | 59.165% | 0.00715363983383 | 0.0251874092106 | 0.00702209816498 |

Worst means the largest individual error per method. The last column isolates preload transfer by replaying the known calibration vector and clock. It is a diagnostic, not a lower bound. The oracle midpoint maximum fraction of tolerance was 0.0

| Family | Oracle failures | Joint failures | Cauchy failures |
|---|---:|---:|---:|
| fast-x | 0 | 4 | 11 |
| oblique-y | 0 | 4 | 10 |
| crossing-z | 0 | 4 | 8 |
| slow-x | 0 | 4 | 12 |
| drift-y | 0 | 4 | 10 |
| long-z | 0 | 4 | 7 |
| pooled | 0 | 2 | 6 |
