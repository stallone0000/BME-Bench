# Role A repair and verification

## Scope

This repair supersedes the first Role A handoff. The original B report remains the historical failure record. The private source record in `PROVENANCE.md` maps the full text to the pinned implementation. The paper explicitly discusses the failure of symmetry and steady periodicity assumptions in pathological gait. We use the lower back and both dorsal feet from its placement study. The virtual recorder extends the study to three devices with separate clocks and a paired calibration walk. All results below concern generated data only.

The offline CPU path uses the original quaternion vector operators on each device, linear regridding to master time, the original overlapping-window code, and an unmodified copy of the upstream sequence regressor. Its two convolutions, bidirectional recurrent layer and normalized regression head process both records on every trial. The reduced widths and synthetic source checkpoint support repeatable CPU inference. The released checkpoint is unchanged. The solver is installed by replacing only the final function regions of the two instrument modules. The verifier stages those modules with the fixed instrument and checks the state digest, prefix bytes and forward calls. The calibration and field network traces are features in the support estimator. Simply returning an independent executable leaves both required edits missing.

## Responses to the defect report

- The old beacon-only model failed when several seconds of successive observations shared a bias. The replacement projects each foot’s local motion onto the participant’s calibrated trunk motion and load share. Sliding, robust lag comparisons yield fractional alignment estimates. A bounded-influence estimate corrects the global phase offset. Jitter is estimated from consecutive beacon offset differences so that long runs of corrupted stamps do not dominate its scale. A curvature-penalized spline combines the two signals through separate robust weights. It constrains offset and slope, including at lost packets. The short interface probe uses a bounded median offset.
- Total load now comes from a participant-specific two-sided regression of net reaction on the three trunk accelerations and both foot vertical accelerations. Local median deviations and channel scales limit spikes. For noisy recordings, a full left/right stride registration provides a second estimate. Its amplitude and timing are fitted locally to the three-site measurements, and the residual spectrum determines how much fast motion to suppress. Slow deviations remain available. The two halves of a stride have distinct empirical profiles.
- Bilateral loading uses a separate bandwidth and the two sequence predictions together with the IMUs. The walk’s measured transfers supply direction-specific profiles. Robust fits estimate time and dilation separately for each event. Under high measured noise a fitted lateral impulse response also contributes forward residuals. The model uses no fixed transfer polynomial, contact duration in ticks, simulator-specific clipping vector, beacon run count or drift covariance. The final correction enforces support and conserves estimated net load.
- The public contract now covers disturbance scale and duration, plate and clock bounds, asymmetry, shared mechanics, timing, the 128-row check, gaps, endpoint holds, precision, sign invariance, repeatability and the full metric aggregation. It contains no estimator or fixture generator. One smoke example exercises the interface.
- All ten numerical limits are tighter than in the original blind evaluation. The independent simulator is byte-identical to Role B’s file. The test launcher limits OpenBLAS to one worker for the small numerical solves. The revised verifier changes the limits, cohort sizes, corresponding forward count and logging of output hashes. Every original scored trial remains in the dev suite. Ten populations each have 20 walks. The populations with prolonged beacon bias, alone and with concurrent disturbances, each have 44 to reduce variability of the maximum. Each population still has weight 1/12. No outliers are removed. The binary decision still requires all 38 checks.

## Evaluation procedure

Development used the original blind seed base 283000, a pilot at 7283000, two cohort-size pilots at 167001269 and 293083432, and the earlier vibration holdout as a regression test. These are calibration data. Neither source training nor inference uses field labels. The final oracle and thresholds were frozen before drawing the new seed base. The private folder `repair/` contains the freeze manifest, original blind files, seed, test harnesses and raw results. In that folder run `./test.sh dev oracle dev1` or substitute `independent` for a new-seed replay. Build `bmebench-a-bme-283-ieeetnsre-deep-learning-based-esti:dev` from the task environment first. The launcher uses automatic removal, two CPUs, all four thread caps set to two, 3 GiB memory and swap combined, and no network. Harbor runs use `./harbor.sh oracle JOB_NAME`. The public image remains CPU-only and root. No external solver-agent trial was run.

### Instrument sensitivity

The private `sensitivity.sh` probe uses the first dev walk in each population. With the neural traces held fixed, shifting just the aligned back, left or right by six ticks changes estimated total load by mean RMS 8.166, 0.788 and 0.651 %BW respectively. With aligned inputs fixed and the add-back applied consistently, six-tick shifts of just the field or lab prior change final bilateral estimates by 3.560 or 1.833 %BW. Shifting just the lab IMUs or just the plates by ten rows changes estimated times by 0.0141 or 0.0147 ticks RMS. Suppressing all field motion changes times by 19.31 ticks RMS. These interventions check dependence on the inputs. They are outside grading and do not estimate accuracy.

### Cohort selection

An expanded 492-walk timing pilot took 160.8–163.5 s under heavy shared-host load. A smaller 232-walk pilot ran in 31.7–61.5 s but the dev bilateral and transfer margins were over 24% and the pilot holdout maximum total margin was 24.57%. These pilots used preliminary limits. A 336-walk pilot subsequently passed the verifier twice per cohort but exposed a precision problem. On seed 190355992 its narrowest margin was 15.99%. On 194943293, clock error in the bias-burst population reached 0.5329 ticks against 0.56, leaving only 4.84%. See `prebalance/results/`. This second result prompted the phase and jitter change above. Both seeds became development evidence.

With the revised estimator, a larger 344-walk stress replay at 194943293 gave 0.1403 ticks in the bias-burst population and a worst clock error of 0.2537 ticks. The matching development maximum was 0.2464. The 344-walk stress loop took 119.34 s. We retained the same populations with 288 independent walks to protect execution time under shared-host load. The 288-walk calibration replay with two BLAS workers took 129.9 and 142.2 seconds on a busy host for bases 283000 and 799394343. It also exposed a 13.58% worst-load margin and dev bilateral and transfer margins of 24.16% and 24.29%. We tightened those pooled limits to 1.34 and 3.85, and allowed 2.42 on worst total, 1.72 on worst bilateral and 5.05 on worst transfer. The oracle, generator, scoring equations and walk counts did not change in that last calibration. We limited BLAS to one worker in the test launcher to reduce CPU contention. All manual runs still use two CPUs and pass the four required thread environment settings. The source and numerical limits were frozen in `freeze.sha256` before drawing the final unseen cohort. Two superseded two-worker repeats were stopped after the launcher changed. Only fresh processes with unchanged inputs count toward acceptance. The saved pilots under `extended/`, `small/`, `prebalance/` and `timing/` are separate from acceptance. For the direct regression against the original blind verifier, `harbor-original.sh` uses the archived task copy with the repaired solution and byte-identical original tests. The release job points at the actual task tree.

Fresh seed base **355003315**. All 288 field participants differ from development. Fixed boundary and repeatability probes are identical in both runs. SHA-256 covers the complete main-suite time and final force arrays in walk order as little-endian float64 values.

| Run | Reward | Passed | Walk seconds | Peak RSS MiB | Forwards |
| --- | --- | --- | --- | --- | --- |
| native-original | 1.0 | 38 | 64.242 | 594.93 | 288 |
| final1 | 1.0 | 38 | 74.054 | 593.62 | 576 |
| final2 | 1.0 | 38 | 65.477 | 594.11 | 576 |
| validation1 | 1.0 | 38 | 69.416 | 594.2 | 576 |
| validation2 | 1.0 | 38 | 62.118 | 594.02 | 576 |
| native-final | 1.0 | 38 | 74.742 | 594.43 | 576 |

- Dev output SHA-256 `25eedb134842bd97f51c00cb1eae851264cd40c76dc90154eb781a2f4942e3d7`
- Fresh output SHA-256 `f9ab8d67e047acf189f9ae0b77b9c9a61d51184569aea1550bf48756234ef8c2`

Harbor 0.28.0 returned 1.0 on both the unchanged original B verifier and the final release, and 0.0 on the release nop. No Harbor exceptions occurred. The longest measured accuracy loop was 74.742 s, giving 8.03× against the 600 s verifier timeout and 7.09× against the 530 s walk limit. The maximum observed verifier RSS was 594.43 MiB. The largest manual oracle cgroup peak was 367.1 MiB. Resource limits and interface constraints are hard guards, with no continuous accuracy credit.

## Accuracy locks

Headroom is 100 × (1 − error / limit). Worst means the maximum regime mean for each metric independently. All comparisons use unrounded numbers. Units follow the public contract.


| Lock | Metric | Limit | Dev | Margin | Fresh | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| pooled | clock | 0.16 | 0.12401 | 22.50% | 0.12740 | 20.38% |
| pooled | bilateral | 1.34 | 1.02389 | 23.59% | 1.09022 | 18.64% |
| pooled | total | 1.61 | 1.27488 | 20.81% | 1.34129 | 16.69% |
| pooled | transfer | 3.85 | 2.92983 | 23.90% | 3.09921 | 19.50% |
| pooled | loading_rate | 0.51 | 0.39446 | 22.66% | 0.41129 | 19.35% |
| regime | clock | 0.32 | 0.24498 | 23.44% | 0.25831 | 19.28% |
| regime | bilateral | 1.72 | 1.34580 | 21.76% | 1.42497 | 17.15% |
| regime | total | 2.42 | 1.93697 | 19.96% | 1.95206 | 19.34% |
| regime | transfer | 5.05 | 3.85321 | 23.70% | 4.00222 | 20.75% |
| regime | loading_rate | 0.59 | 0.46228 | 21.65% | 0.47683 | 19.18% |

All ten margins on each suite meet the 15–24% acceptance range. On the fresh suite, eight also meet the narrower 18–24% target. Pooled total load (16.69%) and worst bilateral (17.15%) fall short of that target. The thresholds remain as frozen before the draw. In the following tables, vectors read clock, bilateral, total, transfer, loading rate. Limits apply to each population independently, including all endpoint and lost rows.

| Population | Development | Fresh |
| --- | --- | --- |
| R01_nominal_field | 0.1012 / 1.0805 / 1.2317 / 3.1033 / 0.3987 | 0.0987 / 1.1158 / 1.2532 / 2.8773 / 0.4025 |
| R02_beacon_bias_bursts | 0.1471 / 1.0211 / 1.1348 / 2.9664 / 0.3841 | 0.1501 / 1.1631 / 1.2954 / 3.3959 / 0.4149 |
| R03_nonlinear_clock_warp | 0.1937 / 1.0481 / 1.3435 / 3.3617 / 0.3862 | 0.2042 / 0.9649 / 1.1154 / 2.9664 / 0.3794 |
| R04_packet_dropouts | 0.1227 / 1.2194 / 1.4859 / 3.4253 / 0.4175 | 0.1198 / 1.3127 / 1.9521 / 3.8695 / 0.4652 |
| R05_mount_vibration | 0.0966 / 0.9436 / 1.2393 / 2.5304 / 0.4078 | 0.0962 / 1.2456 / 1.3290 / 3.4151 / 0.4717 |
| R06_impulsive_artifacts | 0.0980 / 0.9431 / 1.2417 / 2.8423 / 0.3830 | 0.1027 / 1.0948 / 1.2672 / 3.4560 / 0.4098 |
| R07_cadence_drift | 0.1057 / 1.1176 / 1.2866 / 3.1591 / 0.3951 | 0.1005 / 0.9711 / 1.2001 / 2.9610 / 0.4051 |
| R08_asymmetric_limp | 0.0904 / 0.9351 / 1.0088 / 2.5754 / 0.3931 | 0.0908 / 0.9705 / 0.9655 / 2.7970 / 0.4080 |
| R09_brisk_loading_short_ds | 0.0929 / 0.7723 / 1.1962 / 2.5667 / 0.4623 | 0.0980 / 0.7179 / 1.2304 / 2.2055 / 0.4326 |
| R10_slow_prolonged_ds | 0.0980 / 0.7496 / 0.7742 / 1.7802 / 0.2793 | 0.1111 / 0.7709 / 0.7335 / 1.6994 / 0.2615 |
| R11_soft_tissue_coupling | 0.0969 / 1.1103 / 1.4187 / 2.9940 / 0.3718 | 0.0983 / 1.3303 / 1.8311 / 3.5452 / 0.4079 |
| R12_combined_adversarial | 0.2450 / 1.3458 / 1.9370 / 3.8532 / 0.4545 | 0.2583 / 1.4250 / 1.9225 / 4.0022 / 0.4768 |

## Interface and safety checks
All checks are binary. Fractional slack is undefined for exact equality and required edits. All runs passed the hard per-frame constraints on both forces, summed load, foot offsets and adjacent increments, including endpoints and missing rows. The two-sided accuracy computation covers every frame.

| Check family | Dev | Fresh |
| --- | --- | --- |
| integrity_and_anti_bypass | 13 / 13 | 13 / 13 |
| invariants_and_boundaries | 5 / 5 | 5 / 5 |
| determinism_and_statelessness | 1 / 1 | 1 / 1 |
| pooled_sla | 5 / 5 | 5 / 5 |
| resource_and_budget | 2 / 2 | 2 / 2 |

The complete results JSON files give per-check details, including the 128-row probe, array immutability, endpoint gaps, antipodal invariance and repeatability. The last two checks reported zero maximum deviations.
## Historical regression checks

The original 144-trial blind test produced pooled errors 0.1261 / 1.0180 / 1.2733 / 2.9156 / 0.3916 and maxima 0.2444 / 1.2774 / 1.8388 / 3.6757 / 0.4496. The original biased-beacon and combined clock errors are now 0.1584 and 0.2444 ticks. The asymmetric total error is 1.0242% BW. The historical 12409761 regression suite ran through the unchanged private check.py and phantom.py in Docker. Its reward was 1.0, with physical bounds [0.0, 0.6552763985617085, 1.252978696459269]. These historical comparisons use the old ceilings and are separate from the new acceptance population.


| Legacy lock | Metric | Old limit | Error | Margin |
| --- | --- | --- | --- | --- |
| pooled | clock | 0.95 | 0.63487 | 33.17% |
| pooled | bilateral | 1.73 | 1.36997 | 20.81% |
| pooled | total | 1.89 | 1.38509 | 26.71% |
| pooled | transfer | 5.52 | 4.19036 | 24.09% |
| pooled | loading_rate | 0.622 | 0.43517 | 30.04% |
| regime | clock | 1.343 | 0.92886 | 30.84% |
| regime | bilateral | 2.27 | 1.92806 | 15.06% |
| regime | total | 2.49 | 1.82120 | 26.86% |
| regime | transfer | 8.15 | 6.57292 | 19.35% |
| regime | loading_rate | 0.89 | 0.66329 | 25.47% |

## Negative controls

Private files live in `a-controls/`. The nop leaves both starters intact after smoke. The standalone script implements a back-only load proxy outside the instrument. Neither makes the required edits and both fail before scoring. The decoupled and strong controls use the two function bodies from Role B’s respective checks, installed through the same region installer as the oracle. The former interpolates beacons and fits an affine prior calibration. The latter fits Tukey-weighted clock curves and uses low-pass, multi-lag ridge on all IMUs and priors with a physical projection. Both numerical controls complete the full suite.


| Control | Reward | Pass / fail | Pooled errors | Failed regimes | Failed pooled metrics |
| --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 5 / 2 | not scored | not scored | — |
| standalone_bypass | 0.0 | 5 / 2 | not scored | not scored | — |
| decoupled_or_static | 0.0 | 21 / 17 | 1.2687 / 6.5092 / 5.1633 / 15.7169 / 1.9384 | 12 | clock, bilateral, total, transfer, loading_rate |
| strong_competent_baseline | 0.0 | 27 / 11 | 0.9496 / 1.8112 / 2.3721 / 4.0966 / 0.4481 | 7 | clock, bilateral, total, transfer |


| Strong control population | Errors | Missed limits |
| --- | --- | --- |
| R01_nominal_field | 0.3377 / 1.4812 / 2.3955 / 3.2496 / 0.3983 | clock |
| R02_beacon_bias_bursts | 3.6168 / 3.7870 / 2.3595 / 9.3675 / 0.6608 | clock, bilateral, transfer, loading_rate |
| R03_nonlinear_clock_warp | 1.4169 / 1.9227 / 2.2430 / 5.0468 / 0.4381 | clock, bilateral |
| R04_packet_dropouts | 0.2900 / 1.5347 / 2.2691 / 3.1469 / 0.4134 | — |
| R05_mount_vibration | 0.2172 / 1.1285 / 1.9159 / 2.5042 / 0.3704 | — |
| R06_impulsive_artifacts | 0.2497 / 1.8068 / 3.1343 / 4.2238 / 0.5314 | bilateral, total |
| R07_cadence_drift | 0.2967 / 1.2153 / 2.0474 / 2.6282 / 0.3763 | — |
| R08_asymmetric_limp | 0.3333 / 1.1971 / 2.4078 / 2.5650 / 0.3545 | clock |
| R09_brisk_loading_short_ds | 0.2595 / 1.1169 / 2.2109 / 2.9723 / 0.4521 | — |
| R10_slow_prolonged_ds | 0.2668 / 0.9573 / 1.6847 / 1.5397 / 0.2575 | — |
| R11_soft_tissue_coupling | 0.3918 / 1.3260 / 1.7060 / 3.0225 / 0.3899 | clock |
| R12_combined_adversarial | 3.7193 / 4.2611 / 4.0910 / 8.8924 / 0.7352 | clock, bilateral, total, transfer, loading_rate |

## Handoff
The public manifest was regenerated after scanning public text and binary content for identifying strings. The original MIT attribution stays with the private solution. The previous reports are historical evidence. The new measurements cover the indicated cohorts and do not guarantee the same margins for every possible seed or for physical patients.
