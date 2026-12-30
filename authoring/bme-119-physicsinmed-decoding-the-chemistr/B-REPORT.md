# Blind verification of paired-cell dosimetry

**Needs Role A repair.** The native oracle passed 16 of 17 checks and earned 0.0. Record 2 exceeded the individual peroxide ceiling. Record 6 passed with insufficient headroom for both pulse and turnover. All pooled checks passed. The published contract and frozen data were kept unchanged after evaluation.

## Public audit and independence

All 14 public hashes matched PUBLIC-HANDOFF.md. No paper identifiers, personal accounts, machine names, private paths or mirror URLs surfaced. The standard license links were retained. The authorized physics-robotics arm64 base inherits root. The public code couples finite-pulse radiolytic sources, LET-dependent yields, dynamic water chemistry, detector memory and pathway integration through the upstream rate kernel and chunk driver. The task is offline and CPU only. I found no scoring ambiguity requiring a tie-break.

I set aside the pre-existing suite under preexisting-tests, wrote an independent generator and verifier and froze the files in b-freeze.sha256 before examining the solution or previous reports. This is a new draw. Results for earlier records do not establish the same margins here.

## Workload and checks

Records 0–11 use NumPy seeds 119088–119099. Each pair has equal record weight in the pooled RMS. In order they cover high dissolved oxygen and LET endpoints, finite oxygen depletion, acidic and alkaline shifts, zero and near-zero target oxygen, then microsecond bursts. Pulse counts span 24–30. Every train totals 30 Gy and includes final recovery to 500 s. Detector memory updates through missing gates. Noise includes channel drift, calibration offsets, six interval disturbances and both individual and common dropouts. The malformed control tests invalid returns. There is no requirement to handle invalid input outside the contract.

The verifier imports private copies of the fixed operators and checks immutable file hashes and chunk syntax. Each new Python process runs bench.py in /workspace with a temporary input and a new output path. Instrumentation counts reconstruction, chunk construction and every advance call. The driver computes instantaneous rates with the supplied kernel. The grader checks finite shapes, positivity, dose conservation, bounds and every state, turnover and transformed rate against a separate integration of submitted doses. The twelve mandatory record checks include the individual and joint limits. Five pooled checks carry equal record weights. Any failure forces zero reward.

The reference uses LSODA with a product-rule Jacobian and polynomial extension for internal trial states. A separate Radau run on records 0, 2, 8 and 10 differed by at most 1.52e-6 detector noise units, 1.28e-10 µM state, 3.44e-11 µM increment and 5.97e-8 transformed speed. On record 2 alone the state difference was 8.79e-11 µM or less. See b-controls/radau.log and depletion-radau.log.

## Native Harbor 0.28.0 and offline controls

Both native jobs completed with zero exceptions. Oracle verification took 42.604770 s and nop took 10.118408 s. The 600 s timeout permits 14.08× the oracle duration. The highest sampled oracle process tree RSS was 90.512 MiB of 3072 MiB. Sampling every 50 ms can miss transient allocations or detached workers. The same-container checks cannot isolate hostile root code. Manual controls used two CPUs, no network and a 3 GiB Docker memory limit.

| Run | Passed | Failed | Failed records | Failed pool checks | Reward |
|---|---:|---:|---|---|---:|
| oracle | 16 | 1 | 2 | none | 0.0 |
| nop | 0 | 17 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | Pulse, Oxygen, Turnover, Rate, Response | 0.0 |
| standalone-bypass | 0 | 17 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | Pulse, Oxygen, Turnover, Rate, Response | 0.0 |
| malformed | 0 | 17 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | Pulse, Oxygen, Turnover, Rate, Response | 0.0 |
| static | 0 | 17 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | Pulse, Oxygen, Turnover, Rate, Response | 0.0 |
| strong | 10 | 7 | 2, 6, 7 | Pulse, Oxygen, Turnover, Response | 0.0 |
| archived | 16 | 1 | 2 | none | 0.0 |
| manual nop | 0 | 17 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 | Pulse, Oxygen, Turnover, Rate, Response | 0.0 |

The private controls reuse independent Role B implementations. Nop keeps the stubs. Standalone compiles an alternate driver and fails integrity. Malformed returns a wrong length or NaNs. Static propagates nominal doses with full chemistry. Strong uses LSODA, graded implicit sensitivity propagation, nonlinear swept-carrier fitting, jitter regularization and six robust inverse updates with offset and drift. Archived matches the previous_oracle inverse and span files byte for byte.

## Measured errors and limits

Pooled values below are dimensionless ratios against the public scales, including the paired peroxide and acidity RMS. Worst values are in contract units. Headroom is 100 × (1 − oracle / ceiling). The final column gives the minimum ceiling for 15% headroom at this observed error, rounded for display. Recheck discrimination before changing any limit.

| Check | Oracle | Strong | Archived | Ceiling | Headroom | Ceiling at 15% |
|---|---:|---:|---:|---:|---:|---:|
| Pooled Pulse | 0.835917167502315 | 1.19120831585193 | 0.916152364839954 | 1 | 16.4083% | 0.98343196176743 |
| Pooled Oxygen | 0.702160080496789 | 1.05917956706312 | 0.785846287693836 | 1 | 29.7840% | 0.826070682937399 |
| Pooled Turnover | 0.838471813782274 | 1.10377222543219 | 0.902022662475227 | 1 | 16.1528% | 0.986437427979146 |
| Pooled Rate | 0.524454473386145 | 0.693072865186982 | 0.589542917805485 | 1 | 47.5546% | 0.617005262807229 |
| Pooled Response | 0.759388503226586 | 1.14251187999182 | 0.832185674573615 | 1 | 24.0611% | 0.893398239090101 |
| Worst Pulse | 0.00609506558021546 | 0.00915490421686008 | 0.0056156052826824 | 0.0066 | 7.6505% | 0.00717066538848877 |
| Worst Peroxide | 0.00032459953580064 | 0.000561860819693089 | 0.000396675368294601 | 0.000305 | -6.4261% | 0.000381881806824282 |
| Worst Oxygen | 0.00013350389996415 | 0.000214510180993608 | 0.000163290416599764 | 0.00017 | 21.4683% | 0.00015706341172253 |
| Worst Acidity | 0.000115426561087191 | 0.000156681703513034 | 0.000112985571806415 | 0.000215 | 46.3132% | 0.000135795954220225 |
| Worst Turnover | 0.00726895279577422 | 0.0109373164328633 | 0.00684751038932156 | 0.0083 | 12.4223% | 0.00855170917149908 |
| Worst Rate | 0.00175394477552406 | 0.00238049735081547 | 0.00167107859264073 | 0.00269 | 34.7976% | 0.00206346444179301 |
| Worst joint | 1.18595041031335 | 1.8034234080925 | 1.36118976315373 | 1.45 | 18.2103% | 1.39523577683924 |
| Consistency state | 4.17483214665282e-10 | 1.96125116147527e-10 | 3.66511265781355e-10 | 2e-06 | 99.9791% | 4.91156723135626e-10 |
| Consistency increment | 1.57242552312198e-10 | 1.84395415603333e-10 | 4.07801223345494e-11 | 2e-06 | 99.9921% | 1.8499123801435e-10 |
| Consistency asinh speed | 2.50992831767743e-06 | 6.79738280995323e-07 | 1.37590095157514e-06 | 0.0002 | 98.7450% | 2.95285684432639e-06 |

## Reproducible counterexamples

Record 2 uses seed 119090, 26 pulses, measured oxygen 42 µM, target 2.2 µM, pH 6.9 and LET 0.8. Record 6 uses seed 119094, 30 pulses, measured oxygen 125 µM, target 35 µM, pH 7.6 and LET 1.7. All channels are missing at zero-based gates 49–51 for record 2 and 41–43 for record 6. Improve the inverse estimates on these records or recalibrate the individual limits and verify that strong and archived still fail. The independent chemistry checks are well inside tolerance.

| Record and axis | Oracle | Strong | Archived | Ceiling | Headroom | Ceiling at 15% |
|---|---:|---:|---:|---:|---:|---:|
| 2 Pulse | 0.00407863348666932 | 0.00724969252218256 | 0.0051024043474933 | 0.0066 | 38.2025% | 0.00479839233725802 |
| 2 Peroxide | 0.00032459953580064 | 0.000561860819693089 | 0.000396675368294601 | 0.000305 | -6.4261% | 0.000381881806824282 |
| 2 Oxygen | 0.00013350389996415 | 0.000214510180993608 | 0.000163290416599764 | 0.00017 | 21.4683% | 0.00015706341172253 |
| 2 Acidity | 1.64817113735713e-05 | 2.12407185081696e-05 | 2.28270850474221e-05 | 0.000215 | 92.3341% | 1.93902486747897e-05 |
| 2 Turnover | 0.0058206001414907 | 0.00615378402040713 | 0.00613962040105557 | 0.0083 | 29.8723% | 0.006847764872342 |
| 2 Rate | 0.00122286035239295 | 0.00183036045443415 | 0.00160427657711903 | 0.00269 | 54.5405% | 0.00143865923810936 |
| 6 Pulse | 0.00609506558021546 | 0.00915490421686008 | 0.0056156052826824 | 0.0066 | 7.6505% | 0.00717066538848877 |
| 6 Peroxide | 0.00022274045703181 | 0.000371330860019642 | 0.000211359585750402 | 0.000305 | 26.9703% | 0.000262047596508012 |
| 6 Oxygen | 8.79066852395076e-05 | 0.000140242666280049 | 8.4906429690953e-05 | 0.00017 | 48.2902% | 0.000103419629693538 |
| 6 Acidity | 4.43786539483061e-05 | 6.34916483866406e-05 | 4.28217000303271e-05 | 0.000215 | 79.3588% | 5.22101811156543e-05 |
| 6 Turnover | 0.00726895279577422 | 0.0109373164328633 | 0.00684751038932156 | 0.0083 | 12.4223% | 0.00855170917149908 |
| 6 Rate | 0.00175394477552406 | 0.00238049735081547 | 0.00167107859264073 | 0.00269 | 34.7976% | 0.00206346444179301 |

From the repository root, verify the manifest with `(cd tasks/bme-119-physicsinmed-decoding-the-chemistr/tests && sha256sum -c ../../../authoring/bme-119-physicsinmed-decoding-the-chemistr/b-freeze.sha256)`. Native results are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. The following commands rerun both jobs and controls, replacing their logs.

```bash
id=bme-119-physicsinmed-decoding-the-chemistr
b=authoring/$id/b-controls
bash "$b/harbor.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" standalone-bypass malformed static strong archived nop
docker rmi -f bmebench-b-$id:verify || true
```

## Sensitivity check for Role A

Rescoring the stored values with hypothetical individual ceilings of 0.0072 Pulse, 0.000383 Peroxide and 0.00856 Turnover gives the following counts. This changes no pooled scale, consistency limit, joint limit or other individual ceiling. These calculations are diagnostic only. Neither the contract nor the verifier uses these numbers.

| Implementation | Passing checks out of 17 | Remaining failing records | Failing pooled checks |
|---|---:|---|---|
| oracle | 17 | none | none |
| strong | 11 | 2, 6 | Pulse, Oxygen, Turnover, Response |
| archived | 16 | 2 | none |
