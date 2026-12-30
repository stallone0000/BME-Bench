### dev seed 2185927 

| Regime | Increment | Direct | Indirect | Contrast | Bridge |
|---|---:|---:|---:|---:|---:|
| washout | 0.0237584 (20.54%) | 0.0160710 (21.60%) | 0.0013375 (20.39%) | 0.0074594 (21.06%) | 0.2689953 (16.72%) |
| reverse_pulse | 0.0231193 (18.31%) | 0.0159750 (17.44%) | 0.0012119 (20.79%) | 0.0074167 (17.13%) | 0.2557113 (19.84%) |
| sparse_baseline | 0.0226427 (19.99%) | 0.0153998 (20.41%) | 0.0012758 (16.61%) | 0.0071795 (19.78%) | 0.2586836 (18.91%) |
| clustered_visits | 0.0223285 (21.10%) | 0.0151878 (21.51%) | 0.0011704 (23.50%) | 0.0071531 (20.08%) | 0.2622658 (17.79%) |
| late_crossover | 0.0223014 (21.20%) | 0.0153503 (20.67%) | 0.0012284 (19.71%) | 0.0070025 (21.76%) | 0.2504956 (21.47%) |
| high_exchange | 0.0243828 (20.58%) | 0.0170450 (19.98%) | 0.0013928 (19.96%) | 0.0077445 (19.75%) | 0.2527085 (20.78%) |
| pooled | 0.0231016 (17.79%) | 0.0158507 (17.44%) | 0.0012717 (15.78%) | 0.0073300 (17.18%) | 0.2582173 (16.97%) |

SHA-256 of the complete output stream on both runs is `2d825e294402059f9ff0b881854162b23fd5eb3a1f9271240eee1b268e4e6f74`.

### fresh seed 2648605615111773597 

| Regime | Increment | Direct | Indirect | Contrast | Bridge |
|---|---:|---:|---:|---:|---:|
| washout | 0.0234419 (21.60%) | 0.0159027 (22.43%) | 0.0013146 (21.75%) | 0.0072422 (23.36%) | 0.2675621 (17.16%) |
| reverse_pulse | 0.0232637 (17.80%) | 0.0163971 (15.26%) | 0.0012626 (17.48%) | 0.0074543 (16.71%) | 0.2541342 (20.33%) |
| sparse_baseline | 0.0226327 (20.03%) | 0.0153841 (20.50%) | 0.0012389 (19.02%) | 0.0069703 (22.12%) | 0.2553123 (19.96%) |
| clustered_visits | 0.0220623 (22.04%) | 0.0150370 (22.29%) | 0.0011737 (23.29%) | 0.0072398 (19.11%) | 0.2514724 (21.17%) |
| late_crossover | 0.0224782 (20.57%) | 0.0152974 (20.94%) | 0.0012435 (18.73%) | 0.0070465 (21.27%) | 0.2536604 (20.48%) |
| high_exchange | 0.0240230 (21.75%) | 0.0167545 (21.34%) | 0.0014181 (18.50%) | 0.0077001 (20.21%) | 0.2510651 (21.30%) |
| pooled | 0.0229931 (18.17%) | 0.0158075 (17.67%) | 0.0012775 (15.40%) | 0.0072797 (17.74%) | 0.2555953 (17.82%) |

SHA-256 of the complete output stream on both runs is `ee4c5c1546b253b515a60c0cee2e0403f35a834d40a243d078f52dbf6114b07d`.

Across 70 margins the full range is 15.261% to 23.504%. Pooled and tightest regime margins range from 15.261% to 18.306%.

| Oracle | Passed | Wall s | Budget / wall | Worker MiB | Cgroup MiB |
|---|---:|---:|---:|---:|---:|
| oracle-dev-final | 45/45 | 63.326 | 9.47× | 831.1 | 998.7 |
| oracle-dev-repeat | 45/45 | 52.598 | 11.41× | 834.8 | 1007.6 |
| oracle-fresh-final | 45/45 | 54.171 | 11.08× | 834.1 | 1005.9 |
| oracle-fresh-repeat | 45/45 | 55.319 | 10.85× | 836.6 | 1002.9 |

## Control results

The unchanged restored solver earned 1.0 on all 17 archived checks in 337.62 s. All five controls below used the frozen Round 2 dev suite.

| Candidate | Passed | Reward | Regimes missed | Pooled misses | Wall s |
|---|---:|---:|---:|---:|---:|
| `r1_winner` | 5/10 | 0.0 | 1/1 | — | 123.045 |
| `strong_competent_baseline` | 17/45 | 0.0 | 6/6 | 4/5 | 50.880 |
| `decoupled_or_static` | 5/10 | 0.0 | 1/1 | — | 9.464 |
| `standalone_bypass` | 2/3 | 0.0 | — | — | 3.885 |
| `nop` | 2/3 | 0.0 | — | — | 3.570 |

| Candidate and scope | increment | direct | indirect | contrast | bridge |
|---|---:|---:|---:|---:|---:|
| r1_winner washout | 0.1903979 | 0.1507576 | 0.0151943 | 0.0671502 | 0.8644674 |
| washout limits | 0.02990 | 0.02050 | 0.00168 | 0.00945 | 0.32300 |
| strong_competent_baseline washout | 0.0356153 | 0.0260708 | 0.0024839 | 0.0124397 | 0.2950722 |
| strong_competent_baseline pooled | 0.0359549 | 0.0290385 | 0.0029139 | 0.0131478 | 0.2912312 |
| pooled limits | 0.02810 | 0.01920 | 0.00151 | 0.00885 | 0.31100 |
| decoupled_or_static washout | 0.1372299 | 0.1175065 | 0.0131239 | 0.0509346 | 0.5310990 |
