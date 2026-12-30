# Round 1 independent verification

**Needs Role A repair.** Native Harbor oracle scored 0.0. It missed 31 of 78 error ceilings across 11 regimes and the pooled row. 43 of 78 comparisons have less than 15% headroom, measured as 100 × (1 − error / ceiling). The oracle passed all output, calibration, call, replay and resource checks. The strong implementation failed 50 numerical checks.

## Why the calibration does not transfer

The public contract specifies the forward equations and the six RMS reductions. R01–R12 only label rows. The handoff supplies no corresponding parameter distributions. Profile width, amplitude, gap length and placement, noise scale, mixture strength and the joint distribution of disturbances affect identifiability. The independent profiles are choices within the stated model. This establishes a failure on these draws, without implying a failure on Role A's different draws or an impossibility result.

For a reproducible counterexample, call `generate(6)` and `generate(7)` in tests/scans.py with default_rng seeds 7112907 and 7112908. R04 uses 0.054 ordinary noise scale, five-frame network gaps, spike probability 0.035, delay span 1.1 TR, displacement innovation SD 0.23, maximum carry 0.18, nominal second fraction scale 0.12 and retention center 0.65. Mask and calibrate as in judge.py. Combine the two per-scan RMS errors by quadratic mean. The oracle's two censored errors are 0.2897515884394659 and 0.2853137626675673.

A post-freeze diagnostic held the seed and remaining parameters fixed. It also cross-checked the Pearson, run and cohort calculations with NumPy corrcoef. The last line of each parameter sweep is a diagnostic draw if its setting differs from the frozen one. No sweep substitutes for scored measurements.

| Regime | Changed parameter | Retained | Censored | Run | Windows | Change | Cohort |
|---|---|---:|---:|---:|---:|---:|---:|
| R02 | gap frames 0 | 0.11793021 | 0.20631728 | 0.02184940 | 0.04511819 | 0.00610820 | 0.05809824 |
| R02 | gap frames 3 | 0.12163657 | 0.20771604 | 0.02260028 | 0.04712465 | 0.00632156 | 0.05809824 |
| R02 | gap frames 5 | 0.12100900 | 0.22204535 | 0.02319024 | 0.04876450 | 0.00644487 | 0.05809824 |
| R02 | gap frames 7 | 0.12675123 | 0.27004455 | 0.02662506 | 0.05622048 | 0.00835098 | 0.05809824 |
| R02 | gap frames 9 | 0.12521258 | 0.28444753 | 0.02734449 | 0.05857832 | 0.00715764 | 0.05809824 |
| R04 | spike probability 0 | 0.08561228 | 0.14448476 | 0.01684502 | 0.03848127 | 0.00523562 | 0.05778233 |
| R04 | spike probability 0.01 | 0.09855225 | 0.19343459 | 0.02071072 | 0.04682337 | 0.00621386 | 0.05778233 |
| R04 | spike probability 0.02 | 0.10596780 | 0.24556973 | 0.02384278 | 0.05125624 | 0.00628289 | 0.05778233 |
| R04 | spike probability 0.035 | 0.14421027 | 0.28754124 | 0.03016890 | 0.06361593 | 0.00775399 | 0.05778233 |

For repair, specify reproducible per-regime sampling distributions and realistic joint bounds in the public contract or blind handoff. Keep realization seeds and targets hidden. Check independent draws, particularly high spike rates combined with censoring. Improve reconstruction of unobserved responses and delay under impulses or recalibrate the workload and limits together. Require all 78 errors at or below 85% of ceiling and rerun discrimination. Raising the limits to accommodate this oracle alone risks admitting the strong baseline on several axes.

## Independence and execution

All nine public digests matched PUBLIC-HANDOFF.md. The inspected public files contained no publication, personal, host or mirror identifiers. The Dockerfile inherits root from bmebench-base-neuro-signal:arm64. This is an offline simulated multi-echo imaging inverse problem. The fixed PyTorch time, polarity and network expert banks execute on every readout. The submitted modules run via acquisition.reconstruct. The hidden verifier was written from the public files. Existing tests were moved aside unread. The six-file SHA-256 manifest in b-controls/freeze.sha256 predates reading the solution.

The parent computes 25 realizations per scan, including 24 independent cohort repeats with the same block schedule. It checks masked scanner calibration against the pre-echo model. A fresh interpreter receives only signal and scan via numeric NPZ, invokes both classes, records extraction, both correlation calls and forward, and checks input fingerprints. Scanner digests are checked before and after evaluation. The parent checks shape, dtype, finiteness, series bound, least-squares residual, temporal Pearson, matrix bounds, symmetry, unit diagonal and lower-triangle eigenvalues. It scores the edges and all network changes, with each repeat centered separately. Scan 0 repeats after 23 intervening scans. The private temporary directory is removed on exit. Process separation limits accidental leakage. It is not a security sandbox against arbitrary root code.

A separate audit of all 24 scans checked positive definite unit-diagonal libraries, full basis rank, network counts, repeated indices, nonnegative fractions and unit sums at both motion extrema, and summed per-run centered Gram matrices against the stacked implementation. Maximum absolute calibration error even before masking was 9.769962616701378e-15. See b-controls/r1/audit.txt.

The watchdog samples anonymous plus shared memory every 0.2 seconds with a summed RSS fallback, enforces 3 GiB and 570 seconds, and defaults to zero on failure. Full evaluations have 24 scan checks, one replay, 78 comparisons and one completion check. Early exits count recorded checks only. The contract defines no required response to malformed scan inputs. The negative controls exercise malformed submissions instead.

## Workload parameters

Each row has two scans, indexed from zero with seeds 7112901 + index. All have 9% random censoring plus full frames including a boundary, six network gaps, heteroscedastic noise, changing mixtures, packet history, overlapping tails and recurrent event amplitudes. R09 uses AR 0.94, others 0.76. The exact transformations of these scales are in scans.py.

| Regime | Noise | Gap | Spike rate | Delay span | Motion SD | Carry max | Mix scale | Decay center |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R01 | 0.055 | 5 | 0.01 | 1.1 | 0.21 | 0.24 | 0.12 | 0.68 |
| R02 | 0.057 | 7 | 0.013 | 1.3 | 0.24 | 0.23 | 0.13 | 0.72 |
| R03 | 0.076 | 5 | 0.019 | 1.4 | 0.28 | 0.29 | 0.14 | 0.76 |
| R04 | 0.054 | 5 | 0.035 | 1.1 | 0.23 | 0.18 | 0.12 | 0.65 |
| R05 | 0.056 | 5 | 0.012 | 1.8 | 0.21 | 0.24 | 0.13 | 0.72 |
| R06 | 0.053 | 4 | 0.012 | 1.2 | 0.31 | 0.32 | 0.12 | 0.86 |
| R07 | 0.057 | 4 | 0.014 | 1.5 | 0.24 | 0.28 | 0.17 | 0.71 |
| R08 | 0.069 | 9 | 0.018 | 1.3 | 0.28 | 0.25 | 0.14 | 0.77 |
| R09 | 0.055 | 4 | 0.014 | 1.3 | 0.32 | 0.21 | 0.13 | 0.9 |
| R10 | 0.056 | 7 | 0.021 | 1.4 | 0.23 | 0.26 | 0.12 | 0.68 |
| R11 | 0.053 | 5 | 0.015 | 1.1 | 0.25 | 0.42 | 0.12 | 0.8 |
| R12 | 0.073 | 5 | 0.032 | 1.7 | 0.32 | 0.29 | 0.16 | 0.82 |

## Native Harbor 0.28.0 and controls

Both native trials had zero exceptions. Harbor verifier times were 48.201639 s for oracle and 3.896242 s for nop. The 600 s outer limit is 12.45 times oracle verification. The table gives internal monitor times. All scores use the same frozen verifier.

| Run | Reward | Pass | Fail | Total | Seconds | Peak bytes | Stop reason |
|---|---:|---:|---:|---:|---:|---:|---|
| Harbor oracle | 0.0 | 73 | 31 | 104 | 47.604 | 995303424 | completed |
| Harbor nop | 0.0 | 0 | 2 | 2 | 3.221 | 747180032 | exit 1 |
| nop | 0.0 | 0 | 2 | 2 | 3.613 | 746856448 | exit 1 |
| standalone-bypass | 0.0 | 0 | 2 | 2 | 2.608 | 741720064 | exit 1 |
| static | 0.0 | 26 | 78 | 104 | 11.038 | 788750336 | completed |
| strong | 0.0 | 54 | 50 | 104 | 48.586 | 914567168 | completed |
| archived | 0.0 | 17 | 1 | 18 | 570.337 | 1881047040 | timeout |
| tamper | 0.0 | 0 | 2 | 2 | 0.201 | 6176768 | exit 1 |
| mutation | 0.0 | 0 | 2 | 2 | 2.607 | 744054784 | exit 1 |
| nonfinite | 0.0 | 0 | 2 | 2 | 1.804 | 718807040 | exit 1 |
| memory | 0.0 | 0 | 1 | 1 | 1.432 | 3368189952 | memory |
| replay | 0.0 | 25 | 79 | 104 | 9.222 | 789643264 | completed |

The standalone control computes a complete prediction file outside the wrapper. The starter fails at the mask call in both nop and standalone. Static projects zero-filled observations into the response space and copies the measured FC. Strong uses a nine-point delay search, alternating robust regressions, packetwise regularized trajectory solves including history, projected delay updates, innovation whitening and ordered-pair covariance matching. It propagates event memory through centered profiles and shrinks subject FC. The numerical failures span all twelve regimes. Tamper changes the expert digest. Mutation writes to signal. Nonfinite injects NaN. Memory touches a large buffer. Replay varies scale by call number.

The archived control copies all three recovered Round 0 Python files verbatim from a-controls/r0_winner. The first two scans already establish failure independently of runtime. For completed scan pairs below, quadratic means are calculated from the logged per-scan errors, even if the watchdog stops the run before final aggregation.

| Archived pair | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.35087429 | 0.49975371 | 0.06064338 | 0.14202157 | 0.02027207 | 0.08180956 |
| R02 | 0.38973693 | 0.56305851 | 0.06908620 | 0.16109500 | 0.02296519 | 0.08072774 |
| R03 | 0.43837970 | 0.57971835 | 0.07591709 | 0.17514645 | 0.02384354 | 0.08255492 |
| R04 | 0.38655353 | 0.54105907 | 0.06888353 | 0.15888224 | 0.02466157 | 0.07782851 |
| R05 | 0.50563562 | 0.66815576 | 0.08133199 | 0.19062830 | 0.02629719 | 0.08169306 |
| R06 | 0.40576574 | 0.54246111 | 0.07557632 | 0.17436197 | 0.02081605 | 0.08318093 |
| R07 | 0.46574561 | 0.62256750 | 0.07753841 | 0.18113602 | 0.02639928 | 0.07692573 |
| R08 | 0.43717432 | 0.61776130 | 0.07724345 | 0.17651010 | 0.02690303 | 0.08265542 |

## Numerical comparison

Errors and ceilings use round-trip float representations. The headroom column is rounded for display only. Negative values exceed the limit.

| Family | Axis | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|
| R01 | Retained | 0.09055851071908046 | 0.11900847137187627 | 0.0988 | 8.342% |
| R01 | Censored | 0.17253479956330176 | 0.17897612323775064 | 0.1602 | -7.700% |
| R01 | Run | 0.018306795744707657 | 0.02404870416580993 | 0.0243 | 24.663% |
| R01 | Windows | 0.0411151903026774 | 0.055968918217336856 | 0.054 | 23.861% |
| R01 | Change | 0.005614382800611209 | 0.007682527055694729 | 0.0143 | 60.739% |
| R01 | Cohort | 0.05879671776006487 | 0.058159272786536445 | 0.081 | 27.411% |
| R02 | Retained | 0.12675123058067786 | 0.13825969580031455 | 0.104 | -21.876% |
| R02 | Censored | 0.2700445499330928 | 0.3099539354708199 | 0.1807 | -49.444% |
| R02 | Run | 0.02662505778476899 | 0.03169452459011111 | 0.0246 | -8.232% |
| R02 | Windows | 0.05622047964460512 | 0.07180270422240295 | 0.0574 | 2.055% |
| R02 | Change | 0.008350984790332678 | 0.01043141677667231 | 0.0143 | 41.602% |
| R02 | Cohort | 0.05809824200328427 | 0.05762459425668458 | 0.0794 | 26.828% |
| R03 | Retained | 0.13741234147580014 | 0.16850330670054287 | 0.1283 | -7.102% |
| R03 | Censored | 0.2679285194221711 | 0.25464952357029574 | 0.1867 | -43.508% |
| R03 | Run | 0.02890562426601964 | 0.03474075459353076 | 0.0293 | 1.346% |
| R03 | Windows | 0.06194267739155944 | 0.07743784294160488 | 0.0677 | 8.504% |
| R03 | Change | 0.006730629845018213 | 0.008844083530041597 | 0.0166 | 59.454% |
| R03 | Cohort | 0.0587413813908502 | 0.05842328984941208 | 0.0807 | 27.210% |
| R04 | Retained | 0.14421027374789483 | 0.15079836242823783 | 0.1068 | -35.028% |
| R04 | Censored | 0.2875412371910493 | 0.252261421038341 | 0.1685 | -70.648% |
| R04 | Run | 0.030168903612522117 | 0.030475865782075354 | 0.0249 | -21.160% |
| R04 | Windows | 0.0636159266696574 | 0.07006421375278556 | 0.0557 | -14.212% |
| R04 | Change | 0.007753991104727603 | 0.009193518165760431 | 0.0105 | 26.152% |
| R04 | Cohort | 0.057782334210326684 | 0.057782334210326684 | 0.0829 | 30.299% |
| R05 | Retained | 0.11532453569638632 | 0.12336260493034032 | 0.1065 | -8.286% |
| R05 | Censored | 0.2261415217399166 | 0.21271760608695253 | 0.1697 | -33.260% |
| R05 | Run | 0.02393611550952188 | 0.025295777961735315 | 0.0252 | 5.015% |
| R05 | Windows | 0.05101991357081262 | 0.05660834691027459 | 0.0583 | 12.487% |
| R05 | Change | 0.0062607385073876875 | 0.0070696948807518695 | 0.013 | 51.840% |
| R05 | Cohort | 0.05845273697153317 | 0.05845273697153317 | 0.0783 | 25.348% |
| R06 | Retained | 0.09119690113418887 | 0.16471337863791563 | 0.098 | 6.942% |
| R06 | Censored | 0.15440864470506047 | 0.21223747105281754 | 0.1598 | 3.374% |
| R06 | Run | 0.018892508517110693 | 0.03452870306859608 | 0.0265 | 28.708% |
| R06 | Windows | 0.04088410949208995 | 0.08039251337498005 | 0.0589 | 30.587% |
| R06 | Change | 0.004458531139627455 | 0.009514148644977544 | 0.0116 | 61.564% |
| R06 | Cohort | 0.05883489284372607 | 0.05883489284372607 | 0.0852 | 30.945% |
| R07 | Retained | 0.11281179132528162 | 0.1523783758599903 | 0.1103 | -2.277% |
| R07 | Censored | 0.19757378953983307 | 0.2174283437636073 | 0.1622 | -21.809% |
| R07 | Run | 0.022085451985140458 | 0.030090836891297705 | 0.0262 | 15.704% |
| R07 | Windows | 0.04828815972649023 | 0.06572623035765764 | 0.0604 | 20.053% |
| R07 | Change | 0.005288089422787168 | 0.007597774316122344 | 0.0141 | 62.496% |
| R07 | Cohort | 0.05926274743315722 | 0.05865551280992179 | 0.0805 | 26.382% |
| R08 | Retained | 0.1302985391713433 | 0.1656503724925512 | 0.1273 | -2.355% |
| R08 | Censored | 0.31389634195411686 | 0.41729761275084093 | 0.2491 | -26.012% |
| R08 | Run | 0.029843082929002913 | 0.04033242447691039 | 0.0296 | -0.821% |
| R08 | Windows | 0.06668149089966019 | 0.09340205966874805 | 0.0693 | 3.779% |
| R08 | Change | 0.008812085778586484 | 0.012958074913814671 | 0.0134 | 34.238% |
| R08 | Cohort | 0.058977714218245554 | 0.058183173967259846 | 0.0807 | 26.917% |
| R09 | Retained | 0.1095131047128861 | 0.21214388726162026 | 0.1032 | -6.117% |
| R09 | Censored | 0.17515142625404476 | 0.23532135810199986 | 0.1575 | -11.207% |
| R09 | Run | 0.02059079658804434 | 0.0419130684773876 | 0.0246 | 16.298% |
| R09 | Windows | 0.04247018195812456 | 0.09278883420810284 | 0.0563 | 24.565% |
| R09 | Change | 0.00427575215272954 | 0.008898508728546336 | 0.0126 | 66.065% |
| R09 | Cohort | 0.05758713473013486 | 0.05738035370019714 | 0.0801 | 28.106% |
| R10 | Retained | 0.1174706335842255 | 0.13120971109598417 | 0.1024 | -14.717% |
| R10 | Censored | 0.2927220136737414 | 0.29963375546718135 | 0.1887 | -55.126% |
| R10 | Run | 0.028223140914712327 | 0.030891237283429265 | 0.026 | -8.551% |
| R10 | Windows | 0.06218679632401159 | 0.07158904919662024 | 0.061 | -1.946% |
| R10 | Change | 0.007025312567735933 | 0.008123576912531157 | 0.0127 | 44.683% |
| R10 | Cohort | 0.05926599904160765 | 0.05848137807859546 | 0.0783 | 24.309% |
| R11 | Retained | 0.10352081792273898 | 0.1431248641264537 | 0.102 | -1.491% |
| R11 | Censored | 0.20414202142762866 | 0.21439428988465442 | 0.1686 | -21.081% |
| R11 | Run | 0.023038287850538137 | 0.030136651592009206 | 0.0262 | 12.068% |
| R11 | Windows | 0.04592423011113233 | 0.06850410779968086 | 0.0566 | 18.862% |
| R11 | Change | 0.004625272337376301 | 0.007888280068103297 | 0.0126 | 63.291% |
| R11 | Cohort | 0.05931299748798688 | 0.05931299748798688 | 0.0902 | 34.243% |
| R12 | Retained | 0.16926144548337688 | 0.18844981478123485 | 0.1293 | -30.906% |
| R12 | Censored | 0.2916836455685991 | 0.3057112239569406 | 0.1907 | -52.954% |
| R12 | Run | 0.03500866268334859 | 0.03959799513128359 | 0.0319 | -9.745% |
| R12 | Windows | 0.07364962446511317 | 0.0887552854017366 | 0.074 | 0.473% |
| R12 | Change | 0.00789190291667179 | 0.010101890297984837 | 0.0161 | 50.982% |
| R12 | Cohort | 0.05897397134496839 | 0.058523472912103865 | 0.0816 | 27.728% |
| Pooled | Retained | 0.12261891247988613 | 0.15696055543934911 | 0.105 | -16.780% |
| Pooled | Censored | 0.2437252239111733 | 0.2665946983909991 | 0.1715 | -42.114% |
| Pooled | Run | 0.025940424342620977 | 0.0332541287799005 | 0.0254 | -2.128% |
| Pooled | Windows | 0.05552177372393983 | 0.07539351107860401 | 0.0581 | 4.438% |
| Pooled | Change | 0.006599813371373445 | 0.009156786496583837 | 0.0129 | 48.839% |
| Pooled | Cohort | 0.058676526082194175 | 0.05832009154560926 | 0.0777 | 24.483% |

## Reproduction

Run from the benchmark root. The native script replaces the two named verification jobs. Saved verifier logs and diagnostic output are also under b-controls/r1.

```bash
id=bme-117-npjdigitalme-braincsd-a-hierarchic
b=authoring/$id/b-controls
(cd tasks/$id/tests && sha256sum -c ../../../$b/freeze.sha256)
bash "$b/native.sh"
docker build -t bmebench-b-$id:verify "tasks/$id/environment"
bash "$b/r1/run.sh" nop standalone-bypass static strong archived tamper mutation nonfinite memory replay
bash "$b/r1/diagnose.sh"
bash "$b/r1/audit.sh"
docker rmi -f bmebench-b-$id:verify || true
python3 "$b/r1/report.py"
```
