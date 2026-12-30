# Paired-cell dosimetry repair

The original grader reproduced the archived solver's 13/13, including pooled pulse 0.003873345074559 and turnover 0.004933962830273. The new maxima are 0.00370 and 0.00455. All six individual limits tightened. The pool has four single-quantity limits and one peroxide and pH response limit. This balances two chemical outcomes with different worst draws. At a separate pH ceiling of 0.000079, the pilot had only 10.57% headroom. Equal weighting of the two normalized squared errors gives both outcomes a role in the pooled check while the individual bounds prevent trading away either outcome. To limit simultaneous moderate errors within a single exposure, the verifier also caps the RMS of six ratios to the published scales at 1.45. The public contract now specifies the gain range 3–5, cross-talk, memory range, sampling, gate boundaries and offline access.

All 12 frozen NPZ hashes match b-freeze.sha256. Only grade.py differs in that manifest. The physics, score components, record weights, oracle, detector, faults and seeds of this suite are unchanged. The contract and grading code share the limits below. The oracle was unchanged throughout calibration. Results apply to these records and cannot guarantee the same margins for arbitrary randomized draws.

## Physical execution

The driver invokes the edited UnitCell and the upstream chunk builder. Each delivered dose and finite width sets instantaneous production from the interpolated LET yields and rate scaling. Both cells propagate 15 dynamic species through irradiation and recovery to 500 s. The reference obtains the quadratic dynamics from the supplied 73-channel mass-action kernel and derivatives. It propagates log-dose sensitivities, fits a swept modulation with jitter, drift and detector memory, and averages over overlapping disturbance intervals using fixed-seed sampling. Target replay integrates three gross pathways with the state. The upstream endpoint rate kernel supplies speeds. The grader observes all calls, checks immutable files and compares the submitted trajectory against a separate integration of the submitted doses before enforcing the truth-based gates.

The read-only repository check in calibration/golden.log compared 30 Gy runs at 1, 1000 and 1000000 Gy/s in 1% and 5% oxygen with the upstream grid. Absolute differences were below 1.68e-6 µM oxygen, 2.65e-6 µM peroxide and 3.28e-7 minimum pH. See PROVENANCE.md for the paper and source mapping. These are homogeneous water phantoms with no patient outcome claim.

## Oracle verification

Headroom equals 100 × (1 − error / maximum). Frozen seeds are 813207–813218. Two disjoint additional draws use the same design with independent pulse trains, noise, detector parameters and dropouts. The pilot (962451–962462) exposed larger pH errors and lower pooled errors on most other axes. Fresh (962463–962474) is the second independent stress draw. Both were run before finalizing bounds and replayed twice after calibration. All draws are reported. The five pooled errors and the worst joint error are the binding criteria on frozen and fresh. Individual ceilings protect against isolated errors. Some have more than 28% room on one draw because their peaks vary between draws. The pilot also has over 28% room on four pooled axes and is included as a variability check. Peroxide and acidity use scales 0.000200 µM and 0.000080 pH units.

### Frozen

Both runs passed 13/13 with identical score and consistency values. Docker elapsed 56.988 and 63.909 s. The 600 s timeout allows 9.39× the slower time. Maximum cgroup peak was 108.04 MiB of 3072 MiB.

| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Pulse | 0.00302303832635 | 0.0037 | 18.296% | 0.00551051498234 | 0.0066 | 16.507% |
| Peroxide | 0.000163337921386 | paired | — | 0.000231958577175 | 0.000305 | 23.948% |
| Oxygen | 7.89583413925e-05 | 0.0001 | 21.042% | 0.000114303494452 | 0.00017 | 32.763% |
| Acidity | 5.848953736e-05 | paired | — | 0.00011108195079 | 0.000215 | 48.334% |
| Turnover | 0.00375111299676 | 0.00455 | 17.558% | 0.00694899783569 | 0.0083 | 16.277% |
| Rate | 0.00145736500317 | 0.0019 | 23.297% | 0.00195419960614 | 0.00269 | 27.353% |
| Peroxide and acidity | 0.775086196347 | 1 | 22.491% | — | — | — |
| Joint | — | — | — | 1.19341332715 | 1.45 | 17.696% |
| State | — | — | — | 5.66630298238e-10 | 2e-06 | 99.972% |
| Increment | — | — | — | 1.54356319393e-10 | 2e-06 | 99.992% |
| Transformed speed | — | — | — | 6.95915558624e-07 | 0.0002 | 99.652% |
| Total dose error | — | — | — | 7.1054273576e-15 | 1e-06 | 100.000% |

### Fresh

Both runs passed 13/13 with identical score and consistency values. Docker elapsed 53.371 and 55.688 s. The 600 s timeout allows 10.77× the slower time. Maximum cgroup peak was 108.20 MiB of 3072 MiB.

| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Pulse | 0.00283967862572 | 0.0037 | 23.252% | 0.00410773606334 | 0.0066 | 37.762% |
| Peroxide | 0.000158732084616 | paired | — | 0.000256144512452 | 0.000305 | 16.018% |
| Oxygen | 8.14439467496e-05 | 0.0001 | 18.556% | 0.000142554528963 | 0.00017 | 16.144% |
| Acidity | 6.65225543298e-05 | paired | — | 0.000137176466126 | 0.000215 | 36.197% |
| Turnover | 0.00350864497064 | 0.00455 | 22.887% | 0.00535974261303 | 0.0083 | 35.425% |
| Rate | 0.00160069455763 | 0.0019 | 15.753% | 0.00226944406703 | 0.00269 | 15.634% |
| Peroxide and acidity | 0.812816774039 | 1 | 18.718% | — | — | — |
| Joint | — | — | — | 1.1436104787 | 1.45 | 21.130% |
| State | — | — | — | 4.82623718767e-10 | 2e-06 | 99.976% |
| Increment | — | — | — | 8.12155065422e-11 | 2e-06 | 99.996% |
| Transformed speed | — | — | — | 2.52801664491e-07 | 0.0002 | 99.874% |
| Total dose error | — | — | — | 1.06581410364e-14 | 1e-06 | 100.000% |

### Pilot

Both runs passed 13/13 with identical score and consistency values. Docker elapsed 55.880 and 61.106 s. The 600 s timeout allows 9.82× the slower time. Maximum cgroup peak was 108.23 MiB of 3072 MiB.

| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Pulse | 0.00246234062219 | 0.0037 | 33.450% | 0.00426051960874 | 0.0066 | 35.447% |
| Peroxide | 0.000133510413 | paired | — | 0.000211038776601 | 0.000305 | 30.807% |
| Oxygen | 7.08451275277e-05 | 0.0001 | 29.155% | 9.80346087081e-05 | 0.00017 | 42.333% |
| Acidity | 7.06487678291e-05 | paired | — | 0.000181312684255 | 0.000215 | 15.669% |
| Turnover | 0.00313455863463 | 0.00455 | 31.109% | 0.00518028308152 | 0.0083 | 37.587% |
| Rate | 0.00133769361078 | 0.0019 | 29.595% | 0.00213532758414 | 0.00269 | 20.620% |
| Peroxide and acidity | 0.782786152575 | 1 | 21.721% | — | — | — |
| Joint | — | — | — | 1.10796099005 | 1.45 | 23.589% |
| State | — | — | — | 6.04507999213e-10 | 2e-06 | 99.970% |
| Increment | — | — | — | 5.85054782398e-11 | 2e-06 | 99.997% |
| Transformed speed | — | — | — | 2.7562886894e-07 | 0.0002 | 99.862% |
| Total dose error | — | — | — | 7.1054273576e-15 | 1e-06 | 100.000% |

## Frozen controls

Nop leaves the entry points unimplemented. Standalone supplies a separate solver and leaves the mandatory path untouched. Static replays programmed doses with full chemistry. Independent strong fits a robust trend and free doses through the sensitivity map. Strong competent fits a frequency grid with varying quadratures, nonlinear refinement and robust nuisance and pulse fitting. The archived oracle adds a swept carrier and interval despiking. The exact Role B strong control in a-controls/b_strong fits a modulated sweep and uses Huber corrections with graded implicit sensitivities. All controls used fresh offline containers.

| Control | Passed | Failed | Failed records (zero-based) | Pool | Reward |
|---|---:|---:|---|---|---:|
| nop | 0 | 13 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | fail | 0.0 |
| standalone_bypass | 0 | 13 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | fail | 0.0 |
| decoupled_or_static | 0 | 13 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | fail | 0.0 |
| independent_strong | 6 | 7 | 2, 4, 5, 7, 8, 10 | fail | 0.0 |
| strong_competent_baseline | 7 | 6 | 2, 4, 7, 8, 10 | fail | 0.0 |
| previous_oracle | 8 | 5 | 1, 4, 7, 10 | fail | 0.0 |
| b_strong | 6 | 7 | 1, 4, 5, 7, 8, 10 | fail | 0.0 |

| Control | Pulse | Peroxide | Oxygen | Acidity | Turnover | Rate |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.190343341301 | 0.0355458313801 | 0.0141466551719 | 0.00841238394209 | 0.255478750226 | 0.104249938271 |
| independent_strong | 0.0078020232933 | 0.000376989043543 | 0.000160607784362 | 0.000110395463864 | 0.00916257030006 | 0.00324422333803 |
| strong_competent_baseline | 0.00595031505365 | 0.000320993700165 | 0.000132092809163 | 9.44621266052e-05 | 0.00677208022643 | 0.00262816866156 |
| previous_oracle | 0.00387334507456 | 0.00021818443841 | 0.000109209836069 | 8.97873149589e-05 | 0.00493396283027 | 0.00192953726729 |
| b_strong | 0.00510692975184 | 0.000295355700413 | 0.000132864352089 | 0.000102523867365 | 0.00641202630187 | 0.00239453576681 |

Individual violations for strong_competent_baseline

* Record 2 (depletion) exceeded Pulse, Peroxide, Oxygen, Rate, Joint.
* Record 4 (alkaline) exceeded Pulse, Peroxide, Oxygen, Turnover, Rate, Joint.
* Record 7 (acidic) exceeded Peroxide, Oxygen, Rate, Joint.
* Record 8 (anoxic_target) exceeded Pulse, Peroxide, Turnover, Rate, Joint.
* Record 10 (intermittent) exceeded Acidity, Joint.

Individual violations for previous_oracle

* Record 1 (flash) exceeded Rate.
* Record 4 (alkaline) exceeded Pulse, Peroxide, Oxygen, Turnover, Rate, Joint.
* Record 7 (acidic) exceeded Peroxide, Oxygen, Rate, Joint.
* Record 10 (intermittent) exceeded Acidity, Joint.

Individual violations for b_strong

* Record 1 (flash) exceeded Rate.
* Record 4 (alkaline) exceeded Pulse, Peroxide, Oxygen, Turnover, Rate, Joint.
* Record 5 (alkaline) exceeded Pulse, Turnover, Joint.
* Record 7 (acidic) exceeded Peroxide, Oxygen, Rate, Joint.
* Record 8 (anoxic_target) exceeded Pulse, Peroxide, Turnover, Rate, Joint.
* Record 10 (intermittent) exceeded Acidity, Joint.

## Audit trail

Run bash calibration/verify.sh from this authoring directory and then python3 calibration/summarize.py. The final runs have suffixes 5 and 6. Each launch uses --rm, no network, two CPUs and 3 GiB. Logs include cgroup peaks in bytes. The solution smoke passed. The old grader is saved as calibration/original-grade.py. The two additional model.py files differ from the frozen generator only by seed. The public hash manifest covers the 14 agent-facing files. The freeze manifest remains the original Role B historical record.
