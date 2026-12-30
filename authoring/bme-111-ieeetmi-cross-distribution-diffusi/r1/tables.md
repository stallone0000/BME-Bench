| Run | Reward | Pass / 38 | Regimes over limit | Pooled failures | Maximum probe error | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| oracle_dev | 1.0 | 38 | 0 | 0 | 8.88e-15 | 139.01 |
| oracle_dev_repeat | 1.0 | 38 | 0 | 0 | 8.88e-15 | 110.69 |
| oracle_fresh | 1.0 | 38 | 0 | 0 | 8.44e-15 | 162.67 |
| oracle_fresh_repeat | 1.0 | 38 | 0 | 0 | 8.44e-15 | 54.74 |
| r0_winner | 0.0 | 13 | 4 | 5 | 8.88e-15 | 160.52 |
| strong_competent_baseline | 0.0 | 28 | 4 | 2 | 8.88e-15 | 159.83 |
| decoupled_or_static | 0.0 | 34 | 3 | 1 | 8.88e-15 | 167.19 |
| standalone_bypass | 0.0 | 1 | 4 | 5 | 21.2 | 23.35 |
| nop | 0.0 | 1 | 4 | 5 | 21.2 | 29.20 |
| lsqr_adapter | 0.0 | 13 | 4 | 5 | 8.88e-15 | 31.89 |

Slowest sequential end-to-end oracle verification took 110.687 s including Python startup, giving 5.29× against the inner cutoff and 5.42× against the task budget. The largest sampled sum of RSS for the oracle trials was 984,780,800 bytes.

The strong TV baseline exceeded the following limits.

* drift_reversal failed temporal.
* long_tail failed attenuation, temporal, section, calibration.
* pooled failed temporal, section.
* spectrum_switch failed section.
* view_dropout failed temporal, section.

## Error budgets

Each maximum is the largest of four regime maxima, hence the largest of twelve examination errors. Headroom is 100 × (1 − error / ceiling) on each binding maximum and pooled statistic.

| Axis | Scope | Limit | Dev | Margin | Fresh | Margin | Strong | R0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| attenuation | pooled | 0.0017 | 0.0013610195 | 19.94% | 0.0013637637 | 19.78% | 0.0016235441 | 0.1635984 |
| attenuation | max | 0.0018 | 0.0014384624 | 20.09% | 0.001453879 | 19.23% | 0.0021551924 | 0.1975536 |
| temporal | pooled | 0.0009 | 0.00070642006 | 21.51% | 0.00071715295 | 20.32% | 0.0010652971 | 0.1042943 |
| temporal | max | 0.001092 | 0.00085210236 | 21.97% | 0.00089630328 | 17.92% | 0.0017059477 | 0.1499485 |
| section | pooled | 0.000855 | 0.00066534101 | 22.18% | 0.00067668313 | 20.86% | 0.0009593573 | 0.03167266 |
| section | max | 0.000934 | 0.00073418928 | 21.39% | 0.00077231301 | 17.31% | 0.001842183 | 0.04297474 |
| calibration | pooled | 0.00174 | 0.0013552922 | 22.11% | 0.0013552198 | 22.11% | 0.0017108168 | 0.4522269 |
| calibration | max | 0.002023 | 0.0016036593 | 20.73% | 0.0015646796 | 22.66% | 0.00227215 | 0.4924931 |
| projection | pooled | 0.01065 | 0.0085023483 | 20.17% | 0.0085297997 | 19.91% | 0.0085222455 | 3.57485 |
| projection | max | 0.0119 | 0.0094149877 | 20.88% | 0.0097373939 | 18.17% | 0.0095313233 | 4.674249 |
