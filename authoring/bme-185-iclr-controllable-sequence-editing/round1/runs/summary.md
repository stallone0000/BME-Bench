### dev seed 713927 

| Metric | Pooled | Limit | Margin | Tightest cohort | Score | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|
| increment | 0.02239277 | 0.02770 | 19.16% | lagged_sampling | 0.02412794 | 0.02955 | 18.35% |
| direct | 0.01501603 | 0.01860 | 19.27% | lagged_sampling | 0.01639170 | 0.01990 | 17.63% |
| indirect | 0.00121010 | 0.00150 | 19.33% | alternating | 0.00124186 | 0.00153 | 18.83% |
| contrast | 0.00695687 | 0.00860 | 19.11% | lagged_sampling | 0.00758403 | 0.00922 | 17.74% |
| offset | 0.00332081 | 0.00408 | 18.61% | late_crossover | 0.00348953 | 0.00418 | 16.52% |

All 55 individual margins span 16.52% to 27.04%.

### fresh seed 1963843123094093489 

| Metric | Pooled | Limit | Margin | Tightest cohort | Score | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|
| increment | 0.02233582 | 0.02770 | 19.37% | delayed_withdrawal | 0.02247241 | 0.02790 | 19.45% |
| direct | 0.01497627 | 0.01860 | 19.48% | lagged_sampling | 0.01607451 | 0.01990 | 19.22% |
| indirect | 0.00122198 | 0.00150 | 18.53% | high_exchange | 0.00132803 | 0.00164 | 19.02% |
| contrast | 0.00699874 | 0.00860 | 18.62% | lagged_sampling | 0.00755781 | 0.00922 | 18.03% |
| offset | 0.00334689 | 0.00408 | 17.97% | washout | 0.00349158 | 0.00418 | 16.47% |

All 55 individual margins span 16.47% to 26.17%.

| Oracle | Pass | Wall seconds | Budget / wall | Peak MiB |
|---|---:|---:|---:|---:|
| dev final | 68/68 | 33.140 | 18.10× | 902.0 |
| dev repeat | 68/68 | 27.477 | 21.84× | 904.2 |
| fresh final | 68/68 | 31.039 | 19.33× | 899.7 |
| fresh repeat | 68/68 | 32.068 | 18.71× | 904.3 |

## Discrimination on dev

| Candidate | Checks passed | Reward | Regimes with ≥2 misses | Pooled misses | Seconds |
|---|---:|---:|---:|---:|---:|
| `r0_winner` | 4/9 | 0.0 | 1/1 | — | 149.584 |
| `strong_competent_baseline` | 13/68 | 0.0 | 10/10 | 5/5 | 37.996 |
| `decoupled_or_static` | 4/9 | 0.0 | 1/1 | — | 5.451 |
| `standalone_bypass` | 1/2 | 0.0 | — | — | 5.605 |
| `nop` | 1/2 | 0.0 | — | — | 2.393 |

| Run | Increment | Direct | Indirect | Contrast | Offset |
|---|---:|---:|---:|---:|---:|
| r0_winner washout | 0.05839578 | 0.04993546 | 0.00550340 | 0.02236784 | 0.02966721 |
| washout limits | 0.02955 | 0.01990 | 0.00164 | 0.00922 | 0.00418 |
| strong_competent_baseline washout | 0.03375317 | 0.02317739 | 0.00195800 | 0.01049985 | 0.00948942 |
| strong_competent_baseline pooled | 0.03417385 | 0.02395630 | 0.00200893 | 0.01110318 | 0.01051579 |
| pooled limits | 0.02770 | 0.01860 | 0.00150 | 0.00860 | 0.00408 |
| decoupled_or_static washout | 0.04614388 | 0.03241104 | 0.00282179 | 0.01496731 | 0.02502025 |
