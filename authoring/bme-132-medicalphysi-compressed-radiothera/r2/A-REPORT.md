# Role A repair · Round 2

## Scope and evidence

The Round 1 report identified a cap violation and a passing projected refit. The earlier Round 0 audit covered a different task version. All observations below use the adaptive verifier in Docker on ARM64. The logs in r2 include startup, starter and installed smoke, solution installation and grading. The original B generator in frozen.py has SHA-256 72546c351fbbb83b59a238604d79a295e04a42eeb7a26a2ad322d76f89828c64. The dev suite uses seed 78211 with the new localized fluence boost and two terminal field restrictions. The fresh seed is 4269217. It was first run after fixing the oracle. Two worst-case ceilings (Fields and Delivery) were tightened after reviewing margins. The final Docker reruns reproduce every measurement and pass flag from the prior runs in r2/prepin. Seed 911819 is a development pilot. Seed 867163 was generated after all thresholds and solver code were fixed for a second independent blind check. Each seed advances by 197 per family and one per variant. These are synthetic photon calculations with no patient validation.

## Execution path

The verifier freezes both framework prefixes and the package initializer. It runs the original strict threshold and seeded residual decomposition for every course, keeps the CSR support and evaluates the adapted lifted dose expression with registered x and its latent product. A separate dense calculation provides the feedback and reference field doses. The two unprivileged workers exchange only the submitted numerical model through the parent. Commands precede future telemetry. The full paper mapping is in PROVENANCE.md.

The oracle balances residual, field, sensitivity and anticipated field delivery errors by jointly optimizing both factors and nonnegative CSR values. The adjoint weight rose from 70 to 140 and the delivery weight from 115 to 135. The controller plans in normalized units with the current transfer and a discounted forecast. It keeps the next slot explicit and groups later slots with multiplicity in the terminal dose, regularization and biological constraints. The grouped windows approximate future availability. Only the current command is used. The full course is re-evaluated after each observation. This bounds the dense QP size even for eight fractions. The final machine-unit clip follows all scaling. The strict verifier comparison is unchanged. The boundary regression recorded in r2/cap.log gives rescaled 3.795 returned 3.7949999999999995 cap 3.7949999999999995.

## Oracle receipts

| Run | Reward | Pass / fail | Seconds | Cgroup peak bytes | Sampled RSS bytes |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 12 / 0 | 98.178 | 348336128 | 454983680 |
| dev2 | 1.0 | 12 / 0 | 75.281 | 393838592 | 499249152 |
| fresh1 | 1.0 | 12 / 0 | 96.453 | 402530304 | 509014016 |
| fresh2 | 1.0 | 12 / 0 | 64.156 | 335863808 | 442310656 |
| frozen1 | 1.0 | 12 / 0 | 87.746 | 405630976 | 512266240 |
| pilot1 | 1.0 | 12 / 0 | 73.123 | 400588800 | 506871808 |
| blind1 | 1.0 | 12 / 0 | 73.759 | 398065664 | 503521280 |
| blind2 | 1.0 | 12 / 0 | 62.971 | 405889024 | 510320640 |

Repeated dev, fresh and blind results match exactly including every case metric, physical diagnostic and pooled value. Peak memory and elapsed time can vary. The slowest run leaves 6.11× outer and 5.58× inner timeout coverage. Each run uses two CPU cores, single-thread numerical libraries, disabled networking and a 3 GiB memory and swap limit. Cgroup peak and 100 ms aggregate RSS are separate measurements. Sampling can miss short peaks.

## Quantitative checks

Each entry gives measured value and unused percentage of the public ceiling, computed before rounding. Every family contributes two equally weighted courses. Maximum means the worst of all family maxima.

| Axis | Statistic | Limit | Dev | Fresh | B original | Pilot | Blind |
|---|---|---:|---:|---:|---:|---:|---:|
| Kernel | mean | 0.0247 | 0.019693995 (20.27%) | 0.019673561 (20.35%) | 0.019794738 (19.86%) | 0.019764349 (19.98%) | 0.019966633 (19.16%) |
| Kernel | maximum | 0.0288 | 0.02238444 (22.28%) | 0.02293408 (20.37%) | 0.022654252 (21.34%) | 0.023391331 (18.78%) | 0.023729259 (17.61%) |
| Fields | mean | 0.00264 | 0.0021080976 (20.15%) | 0.0020895869 (20.85%) | 0.0021083641 (20.14%) | 0.0021028836 (20.35%) | 0.0021120319 (20.00%) |
| Fields | maximum | 0.00336 | 0.0026643286 (20.70%) | 0.0025613151 (23.77%) | 0.0026723204 (20.47%) | 0.0028339219 (15.66%) | 0.0027250847 (18.90%) |
| Sensitivity | mean | 0.00077 | 0.00061073399 (20.68%) | 0.00062286887 (19.11%) | 0.00061236278 (20.47%) | 0.00062645606 (18.64%) | 0.00062616131 (18.68%) |
| Sensitivity | maximum | 0.00115 | 0.00088965987 (22.64%) | 0.00089224033 (22.41%) | 0.00088302636 (23.22%) | 0.00094012912 (18.25%) | 0.00090801629 (21.04%) |
| Delivery | mean | 0.00101 | 0.00078585806 (22.19%) | 0.00078912957 (21.87%) | 0.00082750662 (18.07%) | 0.0007811825 (22.66%) | 0.00078139106 (22.63%) |
| Delivery | maximum | 0.00137 | 0.0010871842 (20.64%) | 0.0010856408 (20.76%) | 0.001160189 (15.31%) | 0.001042426 (23.91%) | 0.0010436706 (23.82%) |
| Target | mean | 0.0168 | 0.013627732 (18.88%) | 0.013407611 (20.19%) | 0.013213293 (21.35%) | 0.013504497 (19.62%) | 0.013483261 (19.74%) |
| Target | maximum | 0.0181 | 0.014579201 (19.45%) | 0.014238581 (21.33%) | 0.013815552 (23.67%) | 0.014857509 (17.91%) | 0.014034138 (22.46%) |
| Burden | mean | 0.54 | 0.43260231 (19.89%) | 0.43151459 (20.09%) | 0.42812837 (20.72%) | 0.43170509 (20.05%) | 0.43157545 (20.08%) |
| Burden | maximum | 0.548 | 0.43804681 (20.06%) | 0.43762692 (20.14%) | 0.43544453 (20.54%) | 0.43733881 (20.19%) | 0.43609467 (20.42%) |

Hard physical boundaries are feasibility checks. The cap and sweep columns are minimum absolute slack before tolerance. Target floor and covered fraction are minima against 0.90 and 0.95. Peak is the highest normalized fraction dose against 1.28. The last three columns show maximum use of each supplied limit across both dose paths. Zero cap slack is allowed.

| Suite | Cap | Sweep | Floor | Coverage | Peak | Voxel ratio | Mean ratio | Hot ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 0 | 1.229049e-06 | 0.9711546 | 1 | 1.086901 | 0.902308 | 0.8913661 | 0.7530619 |
| fresh1 | 0 | 1.127909e-06 | 0.972398 | 1 | 1.0873 | 0.9022233 | 0.8940405 | 0.7569468 |
| frozen1 | 0 | 1.157658e-06 | 0.9713097 | 1 | 1.055293 | 0.9022201 | 0.8903369 | 0.754511 |
| pilot1 | 0 | 1.002552e-06 | 0.9718986 | 1 | 1.083836 | 0.9038527 | 0.9023661 | 0.7514307 |
| blind1 | 0 | 1.250806e-06 | 0.969319 | 1 | 1.074856 | 0.9026708 | 0.8971325 | 0.749187 |

## Controls

| Run | Reward | Pass / fail | Seconds | Cgroup peak bytes | Sampled RSS bytes |
|---|---:|---:|---:|---:|---:|
| nop | 0.0 | 0 / 12 | 10.413 | 187498496 | 275058688 |
| standalone_bypass | 0.0 | 0 / 12 | 11.732 | 187179008 | 274796544 |
| decoupled_or_static | 0.0 | 0 / 12 | 71.885 | 765599744 | 870137856 |
| strong_competent_baseline | 0.0 | 0 / 12 | 32.220 | 222777344 | 318550016 |
| frozenStrong | 0.0 | 0 / 12 | 20.360 | 222633984 | 318664704 |

The untouched workspace issues zero commands. The separate dense optimizer leaves the required entry points unchanged. Both runs record twelve zero-dose failures and omit undefined Delivery. The static control optimizes each nominal slot without telemetry or feedback. Its individual failures include Target, coverage.

The strong control uses byte-identical copies of B's weighted.inc and optimization.inc. It performs 40 completion updates and 55 projected support steps followed by a current-transfer feedback QP with sweep and organ constraints. On the original generator it reproduces pooled Delivery 0.00210496423901 and Target 0.0137924150236. On the revised suite its pooled Sensitivity is 0.00153036368112 and Delivery is 0.00199733198286. Every course independently exceeds both individual ceilings on both generators. Target and Burden pass for this control. The two discriminating axes measure adjoint response and actual field contributions.

## Reproduction

Run bash reproduce-r2.sh from the authoring directory. For individual runs, build the environment with the designated tag and run repair.sh with the receipt names above. Run python3 handoff.py and python3 r2report.py to check the manifest and receipts. Remove the temporary image afterward. This is a Docker verification handoff for independent Harbor evaluation.
