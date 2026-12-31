# Role A verification

## Scope and implementation

The CPU task recovers interpretable ECG and report projections after a broken bijective join. Each suite contains 23,040 synthetic subjects and 161,280 beat panels, with 8 independent leads and 200 samples per beat. The target has three timing coordinates plus a frontal angle and lateral T and ST amplitudes. Shared physiology generates related but distinct near-neighbours. Reports have batch bias, outliers, omissions and quantization. No private data, checkpoint, patient diagnosis, language parsing or stochastic pretraining is used.

See PROVENANCE.md for the paper and pinned sources. The fixed part of utils_builder.py contains the upstream adaptive median bandwidth, chunked log radial kernel, score kernel and three-way off-diagonal objective, with identifiers neutralized. The verifier checks this prefix against SHA-256 and executes it in its own process. It accepts only projections from the module's Projector subclass. Assignment uses columns restored to original report order. Both hidden correspondence and the true shape matrix remain in the evaluator. One batch at a time crosses the worker pipe. The worker and verifier run in the same container. The integrity check assumes compliance with the ban on accessing hidden files.

The reference aligns triggers across precordial leads and robustly combines channel and beat evidence. It jointly fits overlapping components and baseline using a bounded iteratively reweighted nonlinear least-squares model with analytic derivatives. Limb regression resolves the frontal vector. A masked heavy-tailed correspondence likelihood alternates calibration with doubly normalized weights. The estimate of T visibility affects pairing. Fractional assignments carry uncertainty into imputation and both sets of projected coordinates. Two deterministic gradient steps use the actual upstream kernels for soft pair loss and three-way shape alignment. The grader separately invokes the same fixed operators against true pairing and anatomy. Increasing separation can lower retrieval loss while distorting calibrated distances. Excessive averaging of close neighbours reduces confidence and can merge distinct records.

## Calibration and independence

The initial 24-batch pilot's pure mislink ceiling failed a stress draw (12.30% against 11.7%). The final task counts every wrong link plus uncertain correct links requiring review. It also scores observed and missing fields with differential weights and compares both modalities to clean geometry. Thirty batches per site reduce sampling noise. An initial baseline audit found just three sites violating multiple uniform local ceilings. A second-largest geometry limit now demands broad consistency in addition to the absolute worst-case limit. The reference was unchanged by that grading check. Development seed 207431 and auxiliary calibration seed 897015639 are distinct from independent seed 324719307. The latter had no role in fitting the solver. It was run before and after adding the second-site check. The independent verifier differs only in its seed literal. All listed runs below use the final check.

Private case indices 0–11 stress mixed acquisition, baseline wander, myoelectric interference, motion transients, lead failure, trigger jitter, noisy reporting, sparse reporting, calibration shift, close morphological neighbours, power-line contamination and combined faults respectively. Case mix also shifts by latent coordinate and sign. The public smoke is a single artificial shape check. Harbor parsed the CPU manifest, and the reference passed the smoke.

## Final measurements

Each invocation used a fresh offline ARM64 container under the authorized dev tag, two CPUs, all four requested thread variables at 2, and a 3 GiB memory and swap ceiling. No GPU requested. Times include launch and installation. Memory is cgroup memory.peak. Tests were run directly in Docker. No frontier-agent trial is claimed.

| Suite | Repeat | Reward | Seconds | Peak MiB | Timeout ratio |
|---|---:|---:|---:|---:|---:|
| dev | 1 | 1.0 | 67.101 | 728.5 | 8.9× |
| dev | 2 | 1.0 | 61.892 | 729.1 | 9.7× |
| independent | 1 | 1.0 | 65.921 | 730.1 | 9.1× |
| independent | 2 | 1.0 | 66.850 | 726.5 | 9.0× |

All 12 regime vectors, aggregates, second-site values and rewards match exactly within each pair of repeats. The hard format checks are binary. Both suites passed every shape, finite-value, value-range and module-integrity requirement.

Headroom is 100 × (limit − observed) / limit. Peak means the worst regime separately on each axis. Review counts discrete decisions and is reported as a fraction. No pre-comparison rounding.

| Lock | Axis | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| mean | timing | 0.080 | 0.0650075 | 18.74% | 0.0639679 | 20.04% |
| mean | spatial | 0.090 | 0.0731624 | 18.71% | 0.0729282 | 18.97% |
| mean | report | 0.140 | 0.1132939 | 19.08% | 0.1121840 | 19.87% |
| mean | pair | 0.314 | 0.2505368 | 20.21% | 0.2590359 | 17.50% |
| mean | geometry | 0.196 | 0.1585941 | 19.08% | 0.1586113 | 19.08% |
| mean | review | 0.201 | 0.1596354 | 20.58% | 0.1670139 | 16.91% |
| peak | timing | 0.093 | 0.0759901 | 18.29% | 0.0759045 | 18.38% |
| peak | spatial | 0.106 | 0.0856987 | 19.15% | 0.0846520 | 20.14% |
| peak | report | 0.178 | 0.1491437 | 16.21% | 0.1400630 | 21.31% |
| peak | pair | 0.503 | 0.4070140 | 19.08% | 0.4014248 | 20.19% |
| peak | geometry | 0.255 | 0.2131315 | 16.42% | 0.2032138 | 20.31% |
| peak | review | 0.475 | 0.3906250 | 17.76% | 0.3645833 | 23.25% |
| second | geometry | 0.222 | 0.1742026 | 21.53% | 0.1847560 | 16.78% |

## Mechanical controls

| Control | Reward | Evidence |
|---|---:|---|
| nop | 0.0 | Untouched projection method raised on the first real call. |
| standalone_bypass | 0.0 | A complete alternative in standalone.py was never selected. The required module remained unimplemented. |
| decoupled_or_static | 0.0 | Pooled failures in report, pair, geometry, review. |
| strong_competent_baseline | 0.0 | Pooled failures in spatial, report, pair, geometry. |

The static control shares robust joint waveform fitting but treats reporting as a separate, mean-corrected nearest-record fill. The strong control uses the robust synchronization stage, banked variable projection for P/QRS/ST/T with fitted trends, limb regression, iterated robust offset estimation, masked pseudo-Huber costs, soft transport, exact assignment and confidence-weighted fusion. Both return valid complete projections on all batches.

| decoupled or static | Timing | Spatial | Report | Pair | Geometry | Review |
|---|---:|---:|---:|---:|---:|---:|
| mean | 0.064462 | 0.072172 | 0.241586 | 0.885419 | 0.337591 | 0.466450 |
| peak | 0.077409 | 0.091971 | 0.289402 | 1.213585 | 0.384861 | 0.693750 |

| strong competent baseline | Timing | Spatial | Report | Pair | Geometry | Review |
|---|---:|---:|---:|---:|---:|---:|
| mean | 0.077937 | 0.133924 | 0.154905 | 0.405830 | 0.234466 | 0.197700 |
| peak | 0.096237 | 0.155639 | 0.186930 | 0.626078 | 0.280695 | 0.404687 |

Strong control by regime, with local violations. The largest geometry value receives the absolute 0.255 ceiling. All others must meet 0.222. This gives the control the full permitted exception.

| Site | Timing | Spatial | Report | Pair | Geometry | Review | Violations |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.071069 | 0.127352 | 0.148268 | 0.342619 | 0.216546 | 0.177083 | spatial |
| 1 | 0.084659 | 0.142127 | 0.147385 | 0.298574 | 0.215897 | 0.173958 | spatial |
| 2 | 0.087701 | 0.132748 | 0.154960 | 0.392815 | 0.236182 | 0.170313 | spatial, geometry |
| 3 | 0.075733 | 0.127411 | 0.136202 | 0.287188 | 0.209065 | 0.119271 | spatial |
| 4 | 0.064473 | 0.155639 | 0.157337 | 0.410544 | 0.234701 | 0.146354 | spatial, geometry |
| 5 | 0.075469 | 0.126992 | 0.151798 | 0.355782 | 0.224497 | 0.178125 | spatial, geometry |
| 6 | 0.073446 | 0.132777 | 0.186930 | 0.626078 | 0.280695 | 0.248438 | spatial, report, pair, geometry |
| 7 | 0.071396 | 0.128833 | 0.160610 | 0.450364 | 0.249189 | 0.198437 | spatial, geometry |
| 8 | 0.075480 | 0.137544 | 0.163029 | 0.448120 | 0.248067 | 0.223958 | spatial, geometry |
| 9 | 0.075425 | 0.131635 | 0.143213 | 0.524983 | 0.216656 | 0.404687 | spatial, pair |
| 10 | 0.096237 | 0.119325 | 0.159193 | 0.385383 | 0.248959 | 0.169271 | timing, spatial, geometry |
| 11 | 0.084152 | 0.144707 | 0.149940 | 0.347514 | 0.223328 | 0.162500 | spatial, geometry |

The strong control violates at least two local axes in 9 of 12 regimes. Full numeric logs and run times are in verified/. Reproduction uses finish, check_smoke smoke, controls and blind from this private directory. Remove the dev image afterward.


## Additional post-freeze audit

Seed 758231942 was reserved after all limits were fixed. The separate blind script changes only the seed literal. No solver or scoring change followed this test. The two numeric logs agree exactly including every regime vector. Run 1 earned 1.0 in 56.640 s (10.6× timeout margin), peak 728.9 MiB. Run 2 earned 1.0 in 51.976 s (11.5× timeout margin), peak 728.5 MiB.

| Lock | Axis | Limit | Observed | Headroom |
|---|---|---:|---:|---:|
| mean | timing | 0.080 | 0.0643817 | 19.52% |
| mean | spatial | 0.090 | 0.0736906 | 18.12% |
| mean | report | 0.140 | 0.1128311 | 19.41% |
| mean | pair | 0.314 | 0.2545466 | 18.93% |
| mean | geometry | 0.196 | 0.1577070 | 19.54% |
| mean | review | 0.201 | 0.1651476 | 17.84% |
| peak | timing | 0.093 | 0.0769276 | 17.28% |
| peak | spatial | 0.106 | 0.0849645 | 19.84% |
| peak | report | 0.178 | 0.1388688 | 21.98% |
| peak | pair | 0.503 | 0.4088634 | 18.72% |
| peak | geometry | 0.255 | 0.1903984 | 25.33% |
| peak | review | 0.475 | 0.3505208 | 26.21% |
| second | geometry | 0.222 | 0.1752486 | 21.06% |

All six pooled axes on the additional blind draw remain in the target band. The absolute worst geometry and review caps have 25.33% and 26.21% spare capacity on this extra draw, above the preferred 24% and below the 28% ceiling. The second-largest geometry check remains binding. The two main suites have all margins within 15–24%. Keeping the thresholds fixed avoids using this additional draw for tuning.
