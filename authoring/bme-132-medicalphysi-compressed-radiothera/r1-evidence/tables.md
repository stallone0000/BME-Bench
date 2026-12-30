## Oracle replays

| Run | Reward | Seconds | Sampled peak MiB | 548 s / elapsed |
|---|---:|---:|---:|---:|
| devA | 1.0 | 70.539 | 420.23 | 7.77× |
| devB | 1.0 | 83.120 | 422.34 | 6.59× |
| fresh1 | 1.0 | 71.366 | 420.00 | 7.68× |
| fresh2 | 1.0 | 85.341 | 419.37 | 6.42× |
| holdout | 1.0 | 63.924 | 422.20 | 8.57× |

## Continuous gates

Each cell gives the measured value and remaining percentage of the limit. The individual gate uses the largest case in any regime.

| Axis | Gate | Limit | Development | Fresh validation | First validation replay |
|---|---|---:|---:|---:|---:|
| kernel | pooled | 0.0352 | 0.02847004 (19.12%) | 0.02847527 (19.10%) | 0.02839308 (19.34%) |
| kernel | maximum | 0.0376 | 0.03040234 (19.14%) | 0.03105883 (17.40%) | 0.03020284 (19.67%) |
| fields | pooled | 0.00461 | 0.00372884 (19.11%) | 0.00373544 (18.97%) | 0.00372178 (19.27%) |
| fields | maximum | 0.00502 | 0.00406297 (19.06%) | 0.00419415 (16.45%) | 0.00410645 (18.20%) |
| sensitivity | pooled | 0.00213 | 0.00172465 (19.03%) | 0.00177109 (16.85%) | 0.00172054 (19.22%) |
| sensitivity | maximum | 0.0025 | 0.00193068 (22.77%) | 0.00209199 (16.32%) | 0.00200098 (19.96%) |
| delivery | pooled | 0.00268 | 0.00217366 (18.89%) | 0.00217201 (18.95%) | 0.00215151 (19.72%) |
| delivery | maximum | 0.00308 | 0.00246621 (19.93%) | 0.00257428 (16.42%) | 0.00248302 (19.38%) |
| target | pooled | 0.0182 | 0.01446280 (20.53%) | 0.01479764 (18.69%) | 0.01511774 (16.94%) |
| target | maximum | 0.0247 | 0.01913003 (22.55%) | 0.01957764 (20.74%) | 0.02065744 (16.37%) |
| burden | pooled | 0.537 | 0.43454598 (19.08%) | 0.43506846 (18.98%) | 0.43356911 (19.26%) |
| burden | maximum | 0.553 | 0.44780389 (19.02%) | 0.44720907 (19.13%) | 0.44831415 (18.93%) |

## Physical checks

| Suite | Lowest target D | Lowest V95 | Highest fraction peak | Largest organ means | Largest biological tails | Stored coefficients / dense |
|---|---:|---:|---:|---|---|---|
| devA | 0.952060 | 1.000000 | 1.218933 | 0.378852 / 0.348288 | 0.487826 / 0.392275 | 24.38%–31.45% |
| fresh1 | 0.942817 | 0.996094 | 1.219374 | 0.378828 / 0.348365 | 0.487837 / 0.393230 | 24.45%–31.49% |
| holdout | 0.950445 | 1.000000 | 1.222762 | 0.378854 / 0.348840 | 0.487869 / 0.391873 | 24.43%–31.28% |

Organ summaries take the worse path across both predicted and full doses. Storage counts real coefficients, excluding CSR indices.

## Mechanical controls

Every control completed 12 courses and returned reward 0.0. Regimes and issue counts below exclude pooled failures. Each listed issue is counted at most once per course.

| Control | Failed courses incl. pooled | Local failing regimes | Local issues and course counts |
|---|---:|---:|---|
| r0_winner | 12/12 | 6/6 | windows 12, floor 12, coverage 12, fields 10, delivery 12, target 12 |
| strong_competent_baseline | 12/12 | 6/6 | coverage 12, target 12, floor 5 |
| decoupled_or_static | 12/12 | 3/6 | coverage 1, target 2, full_peak 3, full_hot2 1, compressed_peak 3, compressed_hot2 1 |
| standalone_bypass | 12/12 | 6/6 | fluence 12, floor 12, coverage 12, zero_dose 12, fields 12, sensitivity 12, target 12 |
| nop | 12/12 | 6/6 | fluence 12, floor 12, coverage 12, zero_dose 12, fields 12, sensitivity 12, target 12 |
| r0_replanned | 12/12 | 6/6 | fields 10, delivery 12 |
| mean_only | 4/12 | 3/6 | full_hot1 2, compressed_hot1 2, full_hot2 2, compressed_hot2 2 |

| Control | Pooled kernel | Fields | Sensitivity | Delivery | Target | Burden |
|---|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0328125 | 0.0054856 | 0.0022653 | 0.0066346 | 0.0713495 | 0.2688167 |
| strong_competent_baseline | 0.0284700 | 0.0037288 | 0.0017246 | 0.0023301 | 0.0749472 | 0.4042142 |
| decoupled_or_static | 0.0284700 | 0.0037288 | 0.0017246 | 0.0019967 | 0.0187683 | 0.4255233 |
| standalone_bypass | 0.0324148 | 0.0141573 | 0.0100000 | undefined | 1.0009995 | 0.0000000 |
| nop | 0.0324148 | 0.0141573 | 0.0100000 | undefined | 1.0009995 | 0.0000000 |
| r0_replanned | 0.0328125 | 0.0054856 | 0.0022653 | 0.0065303 | 0.0144976 | 0.4346253 |
| mean_only | 0.0284639 | 0.0037251 | 0.0017230 | 0.0021510 | 0.0143794 | 0.4367076 |
