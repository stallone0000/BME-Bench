# Role A repair verification

The reference scored 1.0 twice on each of three suites. All five controls scored 0.0. Both strong controls exceeded at least three limits per regime in all twelve regimes. The minimum numerical headroom across all three suites was 19.13%. Five pooled axes stayed within 18–24% in every run. Pooled Change reached 24.65% on the first holdout and 22.16% on the second. The discrepancy is reported without changing limits after either holdout.

## Scope and change

The previous Role C report evaluated an earlier phantom. This repair starts with the Round 1 verifier delivered by Role B. All 12 joint profiles, the two scans per profile, seeds, phantom, instrumentation, scoring reductions, replay and hard checks remain intact. The numerical ceiling file changes. The original oracle rerun in repair/before reproduced 31 failures out of 78. Across the audit pair at 3.5% impulse probability it scored 0.287541 censored RMS.

The public contract describes the scan envelope and exact reductions. PUBLIC-HANDOFF.md gives the independent verifier the joint distributions, including mask overlap, profile jitter, motion, nuisance and noise. Only the verifier gets these row distributions. There are no public realization seeds, targets or stress fixtures.

## System execution

The fixed scanner sends the three echoes through real top-one temporal, polarity and network expert banks. The parent checks the masked calibration against its simulated signal, then gives only that signal and acquisition metadata to the worker. The worker fingerprints inputs and observes both model modules on the call path. audit.py checks both forward definitions against the pinned source by AST and validates all 78 limits and public hashes. Details and scope of the adaptations are in PROVENANCE.md.

The solver jointly estimates event innovations, regional delay, nuisance coefficients and packet trajectories. It propagates event carry through the response basis, differentiates interpolated responses and mixture weights, and applies the motion history operator and its adjoint in a block-preconditioned iterative solve. The old first solve gave full Gaussian weight to impulses. The new nine-step schedule starts with inflated variance and continuous robust weights, then recovers near-unit weights in the ordinary noise range. This reduces early fitting of spikes in weakly observed events. A covariance likelihood selects network components. The refinement propagates their centered profile overlaps to cohort connectivity and compensates subject dispersion for uncertainty. No target access or scan identification is used.

## Spike intervention

Only spike probability changes within this diagnostic. Seeds 7112907 and 7112908 retain the same mask, responses, noise and scanner. The diagnostic also cross-checks temporal and repeat correlations against NumPy. Results in repair/spike.txt.

| Probability | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.085489 | 0.144652 | 0.016841 | 0.038483 | 0.005241 | 0.057782 |
| 0.01 | 0.086656 | 0.150684 | 0.017281 | 0.039255 | 0.005196 | 0.057782 |
| 0.02 | 0.089379 | 0.155564 | 0.017891 | 0.040396 | 0.005436 | 0.057782 |
| 0.035 | 0.099775 | 0.170831 | 0.020139 | 0.045455 | 0.006054 | 0.057782 |

## Calibration

Five full pilot suites used base seeds 7112901, 4271100, 6598100, 8314600 and 9820000 with the longer iterative schedule in repair/long.py. Each stream uses base plus scan index. The scored solver uses a reduced iteration budget to limit runtime. The two subsequent validation sets became additional calibration draws. Base 39560127 scored 1.0 but left only 9.90% and 10.98% headroom on two Change checks. After the first adjustment, base 86528301 scored 1.0 but three regime checks on Censored and Run still fell below 15% (minimum 13.41%). All draws are retained. Neither is used as the final unseen test.

The final calibration in repair/calibrate.py uses all seven suites. For each axis compute each regime's sample coefficient of variation over draws, then the RMS of those twelve coefficients. In table order the relative deviations are 2.75%, 6.20%, 3.55%, 3.43%, 11.55% and 1.20%. Sharing this variance estimate prevents a chance low-variance pair of scans in one row from dictating its guard. Each row limit is the larger of the observed maximum and its mean times (1 + three relative deviations), divided by 0.81. Each pooled limit is the seven-draw pooled mean divided by 0.79. Ceilings round up to five decimals. Pooled axes bind across the suite. The target is at least four common pooled axes between 18% and 24%, all pooled axes in 15% to 28% and all individual guards at least 15%. Pair guards cover local variation, especially the 144 network changes and errors in long outages, so individual easier pairs can have more margin. Finite draws do not guarantee a bound for every Gaussian realization.

## Offline Docker results

The dev runs use Role B's seeds. Stress changes only the seed base to 503184251 after calibration. Its pooled Change margin was 24.65%, slightly above the 24% target. I kept the limits fixed and added an independent second stress suite at 64077513 to check variation. All three include the exact replay of scan zero after the other 23 scans. Docker uses ARM64 CPU, two cores, no network, no GPU and a 3 GiB cgroup including the grader. Peak is cgroup memory.peak from the run log, independent of the verifier's 0.2 second samples. Time covers test.sh. All matrix, response-space, amplitude, calibration, API, input and replay checks are mandatory gates without a percentage tolerance margin beyond the contract.

| Run | Reward | Checks passed | Failed numerical limits | Regimes failing ≥2 axes | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| verified-7112901-1 | 1.0 | 104/104 | 0 | 0 | 68.788 | 1004281856 |
| verified-7112901-2 | 1.0 | 104/104 | 0 | 0 | 48.514 | 1012781056 |
| verified-503184251-1 | 1.0 | 104/104 | 0 | 0 | 69.467 | 1007312896 |
| verified-503184251-2 | 1.0 | 104/104 | 0 | 0 | 36.375 | 1004789760 |
| verified-64077513-1 | 1.0 | 104/104 | 0 | 0 | 46.86 | 1005854720 |
| verified-64077513-2 | 1.0 | 104/104 | 0 | 0 | 37.576 | 1006964736 |
| verified-nop | 0.0 | 0/2 | unreached | unreached | 9.327 | 763990016 |
| verified-standalone_bypass | 0.0 | 0/2 | unreached | unreached | 11.5 | 765943808 |
| verified-decoupled_or_static | 0.0 | 26/104 | 78 | 12 | 19.146 | 835112960 |
| verified-strong_competent_baseline | 0.0 | 44/104 | 60 | 12 | 64.066 | 1018978304 |
| verified-strong_b | 0.0 | 50/104 | 54 | 12 | 99.314 | 947539968 |

Nop leaves the legacy mask call untouched. Standalone computes a separate regression and FC archive outside the wrapper. Both stop at the legacy interface. Static uses weighted basis and nuisance regression. The strong competent baseline estimates robust packet histories then fits transit and covariance with propagated uncertainty. The additional Role B baseline uses grid delay initialization, alternating packet and parcel fits, projected delay updates, innovation whitening and ordered pair matching.

| Control | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| verified-decoupled_or_static | 0.607072 | 0.827708 | 0.111201 | 0.222859 | 0.030582 | 0.080208 |
| verified-strong_competent_baseline | 0.182389 | 0.284850 | 0.038441 | 0.084089 | 0.010012 | 0.058672 |
| verified-strong_b | 0.156961 | 0.266595 | 0.033254 | 0.075394 | 0.009157 | 0.058320 |

## Base 7112901

Both executions have identical scan errors and numerical comparisons. Each cell gives RMS and headroom 100 × (1 − RMS / ceiling). Minimum across 78 limits is 20.474%.

| Row | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.085708 (25.14%) | 0.133545 (37.42%) | 0.016497 (29.86%) | 0.037607 (28.24%) | 0.005204 (29.01%) | 0.058797 (21.96%) |
| R02 | 0.093459 (24.09%) | 0.191335 (38.72%) | 0.020232 (29.87%) | 0.045329 (30.41%) | 0.006979 (35.97%) | 0.058098 (23.09%) |
| R03 | 0.115054 (23.96%) | 0.183683 (32.96%) | 0.023063 (26.08%) | 0.052264 (25.36%) | 0.006242 (40.04%) | 0.058741 (22.24%) |
| R04 | 0.099775 (23.30%) | 0.170831 (31.23%) | 0.020139 (24.38%) | 0.045455 (24.67%) | 0.006054 (34.13%) | 0.057782 (23.03%) |
| R05 | 0.094327 (21.01%) | 0.158003 (25.53%) | 0.018689 (21.41%) | 0.041096 (22.56%) | 0.004905 (33.81%) | 0.058453 (22.01%) |
| R06 | 0.084650 (27.46%) | 0.131478 (30.86%) | 0.016946 (27.49%) | 0.037924 (26.97%) | 0.004510 (36.39%) | 0.058835 (22.29%) |
| R07 | 0.094859 (24.52%) | 0.131362 (31.90%) | 0.017405 (28.23%) | 0.039793 (26.23%) | 0.004128 (41.62%) | 0.059263 (21.50%) |
| R08 | 0.105945 (26.03%) | 0.266182 (32.84%) | 0.025091 (29.62%) | 0.058572 (27.51%) | 0.008453 (40.30%) | 0.058978 (21.67%) |
| R09 | 0.092489 (23.63%) | 0.123200 (34.56%) | 0.017094 (26.86%) | 0.037800 (27.96%) | 0.003473 (51.70%) | 0.057587 (22.71%) |
| R10 | 0.093165 (25.63%) | 0.200239 (34.18%) | 0.021121 (27.35%) | 0.048361 (26.65%) | 0.005905 (40.42%) | 0.059266 (21.38%) |
| R11 | 0.086562 (25.38%) | 0.143035 (35.07%) | 0.018273 (27.23%) | 0.040177 (27.90%) | 0.004125 (45.72%) | 0.059313 (22.28%) |
| R12 | 0.118673 (25.47%) | 0.194907 (31.06%) | 0.023692 (26.92%) | 0.053176 (27.01%) | 0.006167 (42.21%) | 0.058974 (21.64%) |
| Pooled | 0.097626 (20.47%) | 0.173553 (22.90%) | 0.020044 (21.52%) | 0.045293 (21.34%) | 0.005674 (20.54%) | 0.058677 (21.33%) |

## Base 503184251

Both executions have identical scan errors and numerical comparisons. Each cell gives RMS and headroom 100 × (1 − RMS / ceiling). Minimum across 78 limits is 19.129%.

| Row | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.090100 (21.30%) | 0.141871 (33.52%) | 0.017695 (24.77%) | 0.039085 (25.42%) | 0.004314 (41.15%) | 0.059168 (21.47%) |
| R02 | 0.088696 (27.96%) | 0.201756 (35.38%) | 0.019789 (31.41%) | 0.045390 (30.32%) | 0.005635 (48.30%) | 0.058230 (22.91%) |
| R03 | 0.116949 (22.70%) | 0.191835 (29.98%) | 0.023168 (25.74%) | 0.052352 (25.23%) | 0.006270 (39.77%) | 0.058657 (22.35%) |
| R04 | 0.098468 (24.30%) | 0.193814 (21.98%) | 0.021289 (20.06%) | 0.046545 (22.86%) | 0.005185 (43.58%) | 0.058087 (22.62%) |
| R05 | 0.086543 (27.53%) | 0.150711 (28.97%) | 0.017270 (27.37%) | 0.038744 (26.99%) | 0.004618 (37.68%) | 0.058111 (22.47%) |
| R06 | 0.085334 (26.88%) | 0.126302 (33.58%) | 0.016621 (28.88%) | 0.037615 (27.57%) | 0.004273 (39.73%) | 0.058891 (22.22%) |
| R07 | 0.089408 (28.86%) | 0.133641 (30.72%) | 0.017616 (27.36%) | 0.040065 (25.72%) | 0.004248 (39.91%) | 0.058902 (21.97%) |
| R08 | 0.112708 (21.31%) | 0.270020 (31.87%) | 0.027014 (24.22%) | 0.060824 (24.72%) | 0.006889 (51.35%) | 0.057980 (22.99%) |
| R09 | 0.093380 (22.90%) | 0.134302 (28.66%) | 0.017063 (26.99%) | 0.038133 (27.32%) | 0.004455 (38.04%) | 0.058528 (21.45%) |
| R10 | 0.088535 (29.33%) | 0.211886 (30.35%) | 0.020901 (28.10%) | 0.047614 (27.78%) | 0.006978 (29.58%) | 0.059351 (21.26%) |
| R11 | 0.089858 (22.54%) | 0.151940 (31.03%) | 0.019445 (22.56%) | 0.041662 (25.23%) | 0.004827 (36.48%) | 0.060119 (21.23%) |
| R12 | 0.119533 (24.93%) | 0.191627 (32.22%) | 0.023543 (27.38%) | 0.053154 (27.04%) | 0.005819 (45.46%) | 0.060864 (19.13%) |
| Pooled | 0.097360 (20.69%) | 0.179670 (20.19%) | 0.020351 (20.32%) | 0.045642 (20.73%) | 0.005380 (24.65%) | 0.058913 (21.02%) |

## Base 64077513

Both executions have identical scan errors and numerical comparisons. Each cell gives RMS and headroom 100 × (1 − RMS / ceiling). Minimum across 78 limits is 20.124%.

| Row | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.089350 (21.96%) | 0.157987 (25.97%) | 0.017229 (26.75%) | 0.038599 (26.35%) | 0.005070 (30.83%) | 0.059198 (21.43%) |
| R02 | 0.087828 (28.66%) | 0.192082 (38.48%) | 0.019592 (32.09%) | 0.044635 (31.48%) | 0.005721 (47.51%) | 0.060281 (20.20%) |
| R03 | 0.112270 (25.80%) | 0.185716 (32.22%) | 0.022520 (27.82%) | 0.050782 (27.48%) | 0.005917 (43.16%) | 0.058533 (22.51%) |
| R04 | 0.099297 (23.66%) | 0.177454 (28.57%) | 0.020438 (23.25%) | 0.045905 (23.92%) | 0.005369 (41.58%) | 0.059117 (21.25%) |
| R05 | 0.092980 (22.14%) | 0.157945 (25.56%) | 0.018575 (21.89%) | 0.041657 (21.51%) | 0.005342 (27.91%) | 0.058989 (21.30%) |
| R06 | 0.087068 (25.39%) | 0.120014 (36.89%) | 0.017116 (26.76%) | 0.038122 (26.59%) | 0.004277 (39.67%) | 0.058296 (23.00%) |
| R07 | 0.094793 (24.57%) | 0.127058 (34.14%) | 0.017995 (25.79%) | 0.040125 (25.61%) | 0.005087 (28.05%) | 0.058432 (22.60%) |
| R08 | 0.110654 (22.74%) | 0.269175 (32.08%) | 0.026392 (25.97%) | 0.059987 (25.76%) | 0.008086 (42.89%) | 0.058994 (21.64%) |
| R09 | 0.091039 (24.83%) | 0.119208 (36.68%) | 0.017152 (26.61%) | 0.037311 (28.89%) | 0.004313 (40.02%) | 0.058736 (21.17%) |
| R10 | 0.090670 (27.63%) | 0.221175 (27.30%) | 0.020597 (29.15%) | 0.047264 (28.31%) | 0.005873 (40.74%) | 0.058318 (22.63%) |
| R11 | 0.091305 (21.29%) | 0.162474 (26.25%) | 0.019438 (22.59%) | 0.043397 (22.12%) | 0.004899 (35.54%) | 0.060027 (21.35%) |
| R12 | 0.122130 (23.30%) | 0.199979 (29.26%) | 0.024087 (25.70%) | 0.054616 (25.03%) | 0.005763 (45.99%) | 0.058842 (21.81%) |
| Pooled | 0.098056 (20.12%) | 0.179189 (20.40%) | 0.020290 (20.55%) | 0.045696 (20.64%) | 0.005558 (22.16%) | 0.058983 (20.92%) |

The independent scanner audit for 7112901 passed for all 24 scans. Maximum absolute calibration residual before masking was 9.769962616701378e-15. It also checked library definiteness, basis rank, motion fractions at both displacement extremes and repeat correlation via a sum of centered Gram matrices.

The independent scanner audit for 503184251 passed for all 24 scans. Maximum absolute calibration residual before masking was 1.0658141036401503e-14. It also checked library definiteness, basis rank, motion fractions at both displacement extremes and repeat correlation via a sum of centered Gram matrices.

The independent scanner audit for 64077513 passed for all 24 scans. Maximum absolute calibration residual before masking was 9.769962616701378e-15. It also checked library definiteness, basis rank, motion fractions at both displacement extremes and repeat correlation via a sum of centered Gram matrices.

## Reproduction

Run bash repair/final.sh and bash repair/spike.sh and bash repair/physics.sh from the authoring directory, then python3 repair/verify.py and python3 repair/report.py. The build uses the authorized dev tag. Remove it after verification. The per-run subdirectories hold verifier JSON, logs and exact test copies. r2-freeze.sha256 covers the complete task. B and C records are historical. This verification uses Docker directly.
