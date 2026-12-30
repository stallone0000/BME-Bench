# Role A repair verification

## Physics and integration

The two editable upstream modules recover a strip input from 40 vessel candidates and fit coupled regional parameters from paired pressure resets. The fixed reporting pipeline calls the batched upstream relaxation and tracer engines for every submission. It also simulates a held-out reset and derives CBF, CBV and MTT. The independent grader checks the source hashes and function calls, immutable inputs, bounds, replay and central-volume identity. The CPU implementation uses the authorized ARM64 image with no network, GPU, clinical files or downloaded weights.

Each suite contains 12 acquisition protocols with five batches of 36 strips, 32 regions and 60 frames each. That gives 69,120 regional estimates. The independent Role B phantoms retain collateral delays, recirculation, low-flow territories, spatially varying detector mixing, coherent spikes, dropouts and pressure challenges. See B-REPORT.md for the exact protocol table. The generator, batch weights and metric definitions are unchanged. Both workers can now process batches across regime boundaries, with reductions still in index order.

## Repair and numerical checks

The original regime 1 witness produced V = 13.853453318610004. The repaired conversion projects the prior-weighted flow onto the interval compatible with both physical bounds at fixed fitted V/F. The witness now gives 13.0. All seven reported columns are bounded. Regime 6 starts at zero discharge. The tracer transition and drive share a 0.02 floor, with zero log-relaxation derivative on the clamped branch. CBF still uses unfloored outflow. See before.log and validation.log.

The reference fits two peak-normalized pulses using batched analytic derivatives, then jointly estimates transport, vascular fraction and drift using robust spatially coupled banded normal equations. Twelve refinement steps include low-frequency spatial regularization of vascular fraction. The single-region upstream routines import their optional SciPy functions on demand. The calibration pilot used the same regional fit with individual SciPy pulse fits. The final reference vectorizes these fits to reduce verification time.

The private validation script compared 480 trajectories against both original scalar routines, checked derivative columns, projected bounds and tested an early pulse with prolonged clamping. The latter numerical test deliberately uses a shorter time step outside the scored family to exercise nonzero sensitivity after the first sample.

```
upstream scalar replay 480 0.0
independent replay deviations 4.440892098500626e-16 4.263256414560601e-14
sensitivity errors [2.4322589498027014e-09, 2.043149760488916e-09, 1.8607546614646253e-09, 1.9729214650876514e-09, 1.8573480531358655e-09, 1.3238147245075993e-09, 5.26355847796367e-10, 5.345353049079904e-10, 2.8755664516211255e-11, 2.590563319415651e-10]
normal equation residual 2.9481625474225837e-15
active floor sensitivity error 5.649600238587932e-10
both flow-volume projection endpoints passed
1 [9.44494069e+01 1.30000000e+01 1.15880327e+01 9.90078070e-01
 1.90125113e-01 5.37561968e-02 7.16974837e-02] 13.0
6 [6.41404015e+01 3.42483762e+00 1.18863830e+01 9.61102722e-01
 3.27219204e-02 1.74626615e-01 1.51065426e-01] 12.26400859476603
```

## Docker measurements

Run final-checks.sh to build, test, audit and remove the dev image. Each run has two CPUs and a 3 GiB cgroup limit. Peak is cgroup memory. The comparison uses all 139 recorded cases, including full precision batch scores. No wall time metric enters the numerical grade.


| Suite | Reward | Checks passed | Seconds | 600 s / time | Peak MiB |
| --- | --- | --- | --- | --- | --- |
| dev-1 | 1.0 | 139/139 | 126.273 | 4.75 | 601.38 |
| dev-2 | 1.0 | 139/139 | 127.689 | 4.7 | 591.23 |
| blind-1 | 1.0 | 139/139 | 120.304 | 4.99 | 596.08 |
| blind-2 | 1.0 | 139/139 | 132.981 | 4.51 | 602.13 |

The first runs overlapped native Harbor, controls and another suite. Both exceeded 120 seconds, so timing.sh also measures full verification one suite at a time. The 600-second Harbor timeout is unchanged. Native Harbor 0.28.0 scored 1.0 with no trial exception in 129.381 verifier seconds under concurrent load. All 139 native results matched dev-1 exactly. repair-job.txt records the separate trial path. The independent Role B job was preserved.

## Continuous gates

The previous limits were set on a different generator and left over 66% pooled headroom on five axes in B's diagnostic probe. recalibrate.py centers the two pilot suites (73149 and 984631) at 20.5% margin, rounding ceilings to six decimals. The independent holdout uses 42759316. Only the seed component changes. Each cell gives error and 100 × (limit − error) / limit. Decisions use unrounded errors.


| Group | Run | Passage | Transit | Storage | Arrival | Response | Flow |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pool | Limit | 0.013232 | 0.016052 | 0.021833 | 0.053913 | 0.032627 | 0.077381 |
| Pool | dev-1 | 0.01052755 (20.44%) | 0.01279830 (20.27%) | 0.01738015 (20.40%) | 0.04292532 (20.38%) | 0.02605546 (20.14%) | 0.06131984 (20.76%) |
| Pool | blind-1 | 0.01055512 (20.23%) | 0.01275277 (20.55%) | 0.01747392 (19.97%) | 0.04289866 (20.43%) | 0.02621253 (19.66%) | 0.06152918 (20.49%) |
| 1 | Limit | 0.012791 | 0.012542 | 0.016413 | 0.050682 | 0.022046 | 0.076394 |
| 1 | dev-1 | 0.01020580 (20.21%) | 0.00993545 (20.78%) | 0.01318795 (19.65%) | 0.04017369 (20.73%) | 0.01771936 (19.63%) | 0.06116522 (19.93%) |
| 1 | blind-1 | 0.01014148 (20.71%) | 0.00978149 (22.01%) | 0.01268282 (22.73%) | 0.04042396 (20.24%) | 0.01709094 (22.48%) | 0.05956414 (22.03%) |
| 2 | Limit | 0.013474 | 0.018477 | 0.027355 | 0.056948 | 0.040164 | 0.077405 |
| 2 | dev-1 | 0.01071294 (20.49%) | 0.01467934 (20.55%) | 0.02195447 (19.74%) | 0.04531698 (20.42%) | 0.03210364 (20.07%) | 0.06097503 (21.23%) |
| 2 | blind-1 | 0.01069936 (20.59%) | 0.01490888 (19.31%) | 0.02154410 (21.24%) | 0.04495495 (21.06%) | 0.03225621 (19.69%) | 0.06231336 (19.50%) |
| 3 | Limit | 0.010861 | 0.010928 | 0.012843 | 0.049727 | 0.020957 | 0.076496 |
| 3 | dev-1 | 0.00867279 (20.15%) | 0.00868708 (20.51%) | 0.01029102 (19.87%) | 0.03956375 (20.44%) | 0.01672780 (20.18%) | 0.06065336 (20.71%) |
| 3 | blind-1 | 0.00860612 (20.76%) | 0.00851564 (22.08%) | 0.01034681 (19.44%) | 0.03889295 (21.79%) | 0.01683593 (19.66%) | 0.06101151 (20.24%) |
| 4 | Limit | 0.014713 | 0.016282 | 0.022785 | 0.048693 | 0.030475 | 0.077418 |
| 4 | dev-1 | 0.01169912 (20.48%) | 0.01314729 (19.25%) | 0.01802991 (20.87%) | 0.03870267 (20.52%) | 0.02433207 (20.16%) | 0.06122634 (20.91%) |
| 4 | blind-1 | 0.01178743 (19.88%) | 0.01318165 (19.04%) | 0.01866506 (18.08%) | 0.03928392 (19.32%) | 0.02526271 (17.10%) | 0.06089601 (21.34%) |
| 5 | Limit | 0.009687 | 0.015074 | 0.016584 | 0.053083 | 0.026137 | 0.076359 |
| 5 | dev-1 | 0.00767208 (20.80%) | 0.01201858 (20.27%) | 0.01299410 (21.65%) | 0.04303622 (18.93%) | 0.02040716 (21.92%) | 0.05994831 (21.49%) |
| 5 | blind-1 | 0.00773280 (20.17%) | 0.01208871 (19.80%) | 0.01351450 (18.51%) | 0.04208038 (20.73%) | 0.02132022 (18.43%) | 0.06140124 (19.59%) |
| 6 | Limit | 0.010809 | 0.010746 | 0.012645 | 0.039024 | 0.016919 | 0.076271 |
| 6 | dev-1 | 0.00862092 (20.24%) | 0.00858826 (20.08%) | 0.01023839 (19.03%) | 0.03100811 (20.54%) | 0.01364415 (19.36%) | 0.06069779 (20.42%) |
| 6 | blind-1 | 0.00862511 (20.20%) | 0.00841515 (21.69%) | 0.01008053 (20.28%) | 0.03099544 (20.57%) | 0.01324884 (21.69%) | 0.06104132 (19.97%) |
| 7 | Limit | 0.013359 | 0.020951 | 0.027227 | 0.056786 | 0.041902 | 0.078801 |
| 7 | dev-1 | 0.01046836 (21.64%) | 0.01632400 (22.08%) | 0.02116599 (22.26%) | 0.04497916 (20.79%) | 0.03302192 (21.19%) | 0.06212729 (21.16%) |
| 7 | blind-1 | 0.01051739 (21.27%) | 0.01653595 (21.07%) | 0.02177077 (20.04%) | 0.04414788 (22.26%) | 0.03323685 (20.68%) | 0.06216442 (21.11%) |
| 8 | Limit | 0.013371 | 0.013201 | 0.016739 | 0.055192 | 0.024461 | 0.076050 |
| 8 | dev-1 | 0.01074845 (19.61%) | 0.01060220 (19.69%) | 0.01343968 (19.71%) | 0.04395626 (20.36%) | 0.01961032 (19.83%) | 0.06050055 (20.45%) |
| 8 | blind-1 | 0.01085524 (18.82%) | 0.01040978 (21.14%) | 0.01362967 (18.58%) | 0.04485644 (18.73%) | 0.02015111 (17.62%) | 0.06059555 (20.32%) |
| 9 | Limit | 0.021587 | 0.027485 | 0.043235 | 0.074068 | 0.068669 | 0.079629 |
| 9 | dev-1 | 0.01734109 (19.67%) | 0.02227696 (18.95%) | 0.03483848 (19.42%) | 0.05953716 (19.62%) | 0.05590236 (18.59%) | 0.06305391 (20.82%) |
| 9 | blind-1 | 0.01703414 (21.09%) | 0.02170755 (21.02%) | 0.03446414 (20.29%) | 0.05824662 (21.36%) | 0.05453940 (20.58%) | 0.06408105 (19.53%) |
| 10 | Limit | 0.010788 | 0.013263 | 0.014817 | 0.051117 | 0.021680 | 0.077659 |
| 10 | dev-1 | 0.00857656 (20.50%) | 0.01046995 (21.06%) | 0.01181150 (20.28%) | 0.04097814 (19.83%) | 0.01723258 (20.51%) | 0.06115467 (21.25%) |
| 10 | blind-1 | 0.00866281 (19.70%) | 0.01052199 (20.67%) | 0.01196464 (19.25%) | 0.04082908 (20.13%) | 0.01746693 (19.43%) | 0.06147274 (20.84%) |
| 11 | Limit | 0.009246 | 0.010623 | 0.013903 | 0.038638 | 0.020036 | 0.077069 |
| 11 | dev-1 | 0.00737234 (20.26%) | 0.00845459 (20.41%) | 0.01113754 (19.89%) | 0.03092598 (19.96%) | 0.01621031 (19.09%) | 0.06160853 (20.06%) |
| 11 | blind-1 | 0.00760489 (17.75%) | 0.00879511 (17.21%) | 0.01135071 (18.36%) | 0.03123414 (19.16%) | 0.01639808 (18.16%) | 0.06087928 (21.01%) |
| 12 | Limit | 0.018102 | 0.023047 | 0.037455 | 0.073003 | 0.058082 | 0.079018 |
| 12 | dev-1 | 0.01424012 (21.33%) | 0.01839595 (20.18%) | 0.02947277 (21.31%) | 0.05692569 (22.02%) | 0.04575385 (21.23%) | 0.06272710 (20.62%) |
| 12 | blind-1 | 0.01439465 (20.48%) | 0.01817135 (21.16%) | 0.02967325 (20.78%) | 0.05883811 (19.40%) | 0.04674318 (19.52%) | 0.06292953 (20.36%) |

## Negative controls

The untouched starter and standalone program leave the two upstream hooks unchanged. The static solver uses vessel medians, bounded priors and constant relaxation. The strong control is a byte-for-byte copy of Role B's independent solver. It rejects vessel outliers, fits pulse pairs, interpolates gaps, iteratively inverts spatial mixing, and jointly fits both runs with robust finite-difference Gauss–Newton, drift and priors.


| Control | Reward | Pass | Fail | Failed regimes | Seconds | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 0 | 1 | Source gate | 0.225 | 18.38 |
| standalone_bypass | 0.0 | 0 | 1 | Source gate | 0.385 | 18.1 |
| decoupled_or_static | 0.0 | 61 | 78 | 12 | 31.54 | 444.01 |
| strong_competent_baseline | 0.0 | 76 | 63 | 12 | 179.253 | 583.93 |

| Strong control | Passage | Transit | Storage | Arrival | Response | Flow | Missed axes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.01833987 | 0.01410082 | 0.01879687 | 0.08539771 | 0.02456520 | 0.06273859 | Passage, Transit, Storage, Arrival, Response |
| 2 | 0.02090362 | 0.02082171 | 0.03501568 | 0.11487809 | 0.04787770 | 0.06266146 | Passage, Transit, Storage, Arrival, Response |
| 3 | 0.01354106 | 0.01033876 | 0.01381871 | 0.07356807 | 0.02157851 | 0.06096699 | Passage, Storage, Arrival, Response |
| 4 | 0.02147188 | 0.01758313 | 0.02975796 | 0.08795113 | 0.03692116 | 0.06225323 | Passage, Transit, Storage, Arrival, Response |
| 5 | 0.01363066 | 0.01932857 | 0.02073592 | 0.09383605 | 0.03061414 | 0.06304725 | Passage, Transit, Storage, Arrival, Response |
| 6 | 0.01301013 | 0.01096134 | 0.01461238 | 0.05355497 | 0.01856015 | 0.06095629 | Passage, Transit, Storage, Arrival, Response |
| 7 | 0.02130689 | 0.02693425 | 0.03703678 | 0.12642204 | 0.05271027 | 0.06552731 | Passage, Transit, Storage, Arrival, Response |
| 8 | 0.02047729 | 0.01440413 | 0.02145752 | 0.10250645 | 0.02915885 | 0.06125451 | Passage, Transit, Storage, Arrival, Response |
| 9 | 0.03731713 | 0.03598407 | 0.05982205 | 0.17740542 | 0.08691948 | 0.06894894 | Passage, Transit, Storage, Arrival, Response |
| 10 | 0.01676838 | 0.01500777 | 0.02054609 | 0.09833507 | 0.02765803 | 0.06192097 | Passage, Transit, Storage, Arrival, Response |
| 11 | 0.01132186 | 0.01049342 | 0.01524410 | 0.05496987 | 0.02104726 | 0.06194581 | Passage, Storage, Arrival, Response |
| 12 | 0.03267672 | 0.02998526 | 0.04964196 | 0.18038212 | 0.06932304 | 0.06696076 | Passage, Transit, Storage, Arrival, Response |
| Pool | 0.02006379 | 0.01882860 | 0.02804050 | 0.10410058 | 0.03891115 | 0.06326518 | Passage, Transit, Storage, Arrival, Response |

The strong control exceeds at least two limits in 12 regimes.
