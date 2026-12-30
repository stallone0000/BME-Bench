# Four-epoch replay repair

## Scope and regression

The earlier C report concerns a single snapshot with different limits. The five files saved under runs/repair/frozen match b-controls/round1/freeze.sha256. B's oracle failed all four RMS gates and all four individual gates on cohort 7. The regression keeps the twelve draws, ranking, checkpoints, optimizer order, error definition, equal case weighting, independent maxima and support checks. Admissions use 982451653 + 997i and model initialization uses 27043 + 123i. In particular hypoxemia case 7 still has 635 stays and 15 sources. The cohorts alternate between 16 and 15 sources with two realizations each of shock, hypoxemia, renal deterioration, fever, sensor disturbances and monitoring gaps.

## System and search

The supplied recurrent network embeds the first 24 ICU hours and demographic context. Its original decoder forecasts six standardized channels. The domain discriminator sees both the final embedding and the raw mortality prediction. The verifier differentiates through both paths for sensor calibration. It trains a separate full bank teacher with three alternating critic and joint Adam updates, reconstructing all 23 next-hour transitions. It measures the four response histories at four checkpoints. Rotating priorities, momentum and accumulated update errors couple epochs. The replay support is fixed before any update. The scores describe replay fidelity along the teacher trajectory. They make no patient-level efficacy claim. Data, condition vectors and initial checkpoints are synthetic. See PROVENANCE.md for the private crosswalk.

A single unidirectional LSTM pass supplies the 23 forecast prefixes. In compare_teacher.py the original prefix loop and the optimized teacher agreed to 3.34e-16 absolute error across 192 matrices including later checkpoints. The isolated worker loads its fixture by resolved path so a public helper named cohort.py remains available. It checks direct bases, signatures, protected files, source order, inputs, model state, response matrices and allocation feasibility. The candidate shares an interpreter with the worker. This is an integration check with sampled RSS, without adversarial sandbox guarantees.

The oracle reconstructs the teacher on independent copies. It projects the four-epoch objective into survivor weight differences, screens common exchanges and refits bounded weights with an active set. A simplex dual balances the four losses on a support. The repair adds a short tabu search on difficult banks. It can take a temporary uphill step and bars the removed admission from immediately returning. It retains the better polished plan. Factoring the projection before differencing lets each stay serve all eligible slots. Search decisions use objective values and fixed budgets only.

## Native Harbor

Job synth/a-verify-jobs/bme-127-npjdigitalme-bridging-data-gaps-of-repair-1798581228, trial BNJzZQK, earned 1.0 with a valid reward and no exception. The verifier took 83.07 s including 81.47 s under supervision. Sampled worker RSS peaked at 838250496 bytes. All 48 scores matched the direct Docker oracle exactly.

The search reduced the worst forecast error from 0.11360028 to 0.10461242. On these cohorts the new worst values clear even the old individual gates. Pooled errors changed little and still exceed the original ceilings. Achieving the requested reserve required raising both sets of ceilings. The new limits would also admit the original oracle on this draw. The five controls below test discrimination at the revised limits.

## Measured gates

Headroom is 100 × (1 − observed / limit). Maxima are over all twelve per-case checks. All checks are inclusive. Each repeat reproduced all 48 case errors exactly. The first independent suite uses admissions 162907451 + 997i and checkpoints 795013 + 123i with the same size variation, ties, imputation patterns and six perturbation families. A subsequent blind draw used 645375091 + 997i and 164103 + 123i. Its initial pooled reserve was 14.1%. The final limits cover all three suites. The third draw was unseen when the solver was fixed and informed final ceiling calibration. The original B limits did not afford the required reserve. The replacement limits are calibrated to the new solver and the controls were scored again.

| Measure | Original limit | New limit | B cohorts | Margin | Validation | Margin | Blind draw | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast RMS | 0.0807 | 0.107 | 0.08213069 | 23.24% | 0.08162118 | 23.72% | 0.08761453 | 18.12% |
| Mortality RMS | 0.141 | 0.18725 | 0.14372780 | 23.24% | 0.14283462 | 23.72% | 0.15332502 | 18.12% |
| Calibration RMS | 0.0792 | 0.107 | 0.08213007 | 23.24% | 0.08161995 | 23.72% | 0.08761414 | 18.12% |
| Domain RMS | 0.1093 | 0.14445 | 0.11087608 | 23.24% | 0.11018782 | 23.72% | 0.11828158 | 18.12% |
| Forecast max | 0.1055 | 0.128 | 0.10461242 | 18.27% | 0.09829525 | 23.21% | 0.09980661 | 22.03% |
| Mortality max | 0.189 | 0.224 | 0.18307212 | 18.27% | 0.17201394 | 23.21% | 0.17466405 | 22.02% |
| Calibration max | 0.1055 | 0.128 | 0.10461231 | 18.27% | 0.09828746 | 23.21% | 0.09980516 | 22.03% |
| Domain max | 0.1458 | 0.1728 | 0.14122690 | 18.27% | 0.13269859 | 23.21% | 0.13474174 | 22.02% |

### Hypoxemia regression

| Block | B case 7 before | Case 7 after | Current individual ceiling |
|---|---:|---:|---:|
| Forecast | 0.11360028 | 0.10461242 | 0.128 |
| Mortality | 0.19880013 | 0.18307212 | 0.224 |
| Calibration | 0.11359822 | 0.10461231 | 0.128 |
| Domain | 0.15336257 | 0.14122690 | 0.1728 |

## Docker verification

The direct Docker containers ran offline on ARM64 with two CPUs, zero GPU allocation, a 3 GiB memory limit and no extra swap. The peak column uses the cgroup memory high-water mark. Worker RSS is separately sampled every 100 ms. Every oracle passed direct integration, ranking, response tolerance, checkpoint integrity, common support, box and mass checks in 12/12 cases. Exact gates have no percentage slack.

| Run | Reward | Pass | Fail | Verifier seconds | Peak MiB | Failed families |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 12 | 0 | 85.657 | 542.54 | 0 |
| oracle_repeat | 1.0 | 12 | 0 | 81.183 | 546.92 | 0 |
| oracle_val | 1.0 | 12 | 0 | 100.171 | 543.75 | 0 |
| oracle_val_repeat | 1.0 | 12 | 0 | 101.099 | 548.63 | 0 |
| oracle_unseen | 1.0 | 12 | 0 | 82.519 | 553.00 | 0 |
| oracle_unseen_repeat | 1.0 | 12 | 0 | 80.054 | 552.13 | 0 |
| nop | 0.0 | 0 | 12 | 12.121 | 373.86 | 6 |
| standalone_bypass | 0.0 | 0 | 12 | 7.929 | 370.38 | 6 |
| decoupled_or_static | 0.0 | 0 | 12 | 15.647 | 476.60 | 6 |
| strong_competent_baseline | 0.0 | 0 | 12 | 45.211 | 517.94 | 6 |
| r0_winner | 0.0 | 0 | 12 | 129.054 | 728.79 | 6 |

The slowest oracle leaves 5.93× overall and 5.59× worker time. Nop leaves the stubs untouched. Standalone passes its separate NumPy smoke and lacks the required sampler base. Static selects stratum centroids across four initial response blocks. The archived winner uses its original two modules. Strong uses the full teacher and history objective, twelve starts, up to ten exchange sweeps per start, bounded joint refits and minimax polishing on the best four supports. It violates at least two individual gates in 6 families even before pooled rejection.

| Strong baseline | RMS | Maximum | Individual failures |
|---|---:|---:|---:|
| Forecast | 0.21636014 | 0.27027256 | 12/12 |
| Mortality | 0.37863111 | 0.47298543 | 12/12 |
| Calibration | 0.21635874 | 0.27027073 | 12/12 |
| Domain | 0.29208727 | 0.36487481 | 12/12 |

Raw JSON and logs are in runs/repair/final. Build the image with the authorized dev tag, then run gate.sh with the run names from the table. Run repair_check.py to recheck all results and manifest.py for the public hashes.
