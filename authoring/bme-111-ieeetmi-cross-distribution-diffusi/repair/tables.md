## Docker verification

| Run | Pass | Fail | Reward | Seconds | Peak cgroup bytes | Failed scans | Failed families |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle1 | 224 | 0 | 1.0 | 39.948 | 740085760 | 0 | 0 |
| oracle2 | 224 | 0 | 1.0 | 34.143 | 715276288 | 0 | 0 |
| nop | 2 | 2 | 0.0 | 2.842 | 530751488 | early exit | early exit |
| standalone_bypass | 2 | 2 | 0.0 | 2.870 | 531062784 | early exit | early exit |
| decoupled_or_static | 146 | 78 | 0.0 | 10.695 | 699736064 | 12 | 6 |
| strong_competent_baseline | 208 | 16 | 0.0 | 32.720 | 713723904 | 7 | 5 |
| tv_standard | 198 | 26 | 0.0 | 42.295 | 678649856 | 10 | 6 |
| tv_extended | 197 | 27 | 0.0 | 63.401 | 739569664 | 10 | 5 |

## Error ceilings

| Axis | Scope | Ceiling | Oracle | Headroom | Strong TV | Independent TV | Extended TV |
|---|---|---:|---:|---:|---:|---:|---:|
| attenuation | pooled | 0.0045 | 0.003648509 | 18.92% | 0.004804623 | 0.005751443 | 0.005664397 |
| attenuation | worst scan | 0.0056 | 0.004469942 | 20.18% | 0.005872303 | 0.009903893 | 0.008918195 |
| edge | pooled | 0.0047 | 0.003823789 | 18.64% | 0.004732313 | 0.005512370 | 0.005505751 |
| edge | worst scan | 0.0052 | 0.004170874 | 19.79% | 0.005329085 | 0.006755100 | 0.006746667 |
| change | pooled | 0.002 | 0.001625649 | 18.72% | 0.002189410 | 0.002023912 | 0.002023439 |
| change | worst scan | 0.00265 | 0.002132337 | 19.53% | 0.002951416 | 0.002597348 | 0.002596440 |
| drift | pooled | 0.0017 | 0.001349017 | 20.65% | 0.001823684 | 0.002306646 | 0.002249742 |
| drift | worst scan | 0.0031 | 0.002455383 | 20.79% | 0.003497380 | 0.004221922 | 0.004185905 |
| stripe | pooled | 0.026 | 0.020209148 | 22.27% | 0.049665507 | 0.055518156 | 0.057173805 |
| stripe | worst scan | 0.05 | 0.039335012 | 21.33% | 0.141939245 | 0.173266112 | 0.122885684 |
| projection | pooled | 0.018 | 0.014508214 | 19.40% | 0.013990000 | 0.015188509 | 0.015184795 |
| projection | worst scan | 0.021 | 0.016962206 | 19.23% | 0.015466892 | 0.017765600 | 0.017750398 |

## Individual failures by acquisition

| ID | Family | Strong TV | Independent TV | Extended TV |
|---|---|---|---|---|
| 0 | sparse | attenuation | attenuation, edge, drift, stripe | attenuation, edge, drift, stripe |
| 1 | sparse | pass | attenuation, edge | attenuation, edge |
| 2 | excursions | edge | attenuation, edge, stripe | attenuation, edge, stripe |
| 3 | excursions | stripe | edge, drift | edge, drift |
| 4 | dropout | pass | edge | edge, stripe |
| 5 | dropout | stripe | stripe | stripe |
| 6 | motion | pass | edge | edge |
| 7 | motion | pass | pass | stripe |
| 8 | impulses | change, drift | edge, drift | edge, drift |
| 9 | impulses | attenuation, edge, change, drift | attenuation, edge, drift, stripe | attenuation, edge, drift, stripe |
| 10 | focal | pass | pass | pass |
| 11 | focal | stripe | stripe | pass |
