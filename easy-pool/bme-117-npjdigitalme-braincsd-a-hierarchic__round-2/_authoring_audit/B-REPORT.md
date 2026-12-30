# Round 3 independent verification

The oracle passes. The two-pass solver misses cohort recovery in R03 and R08 even with zero error assigned to all remaining scans. The unchanged Round 2 winner fails 45 bounds.

## Blind review and design

All nine handoff hashes matched. The public text and filenames contained no publication, origin, host, username, mirror or private path identifiers. The ARM64 neuro-signal image inherits root. The contract defines all window boundaries, targets, reductions and comparisons. No ambiguous tie or missing rule was found.

The previous tests were moved aside unread. B-FREEZE.sha256 records the replacement suite before solution inspection. Both fixed expert forward methods match the upstream Network/FC_SC_gen Python syntax trees. The locked scanner performs the three-echo calibration and network correction on every scan. The grader checks calibration against the simulator and keeps targets in the scoring process. The candidate process receives only the masked calibrated signal and scan fields over a socket. It checks input snapshots, ordered method execution and the PyTorch refinement class. Results return as fixed-size numeric buffers. The shared root container does not provide security isolation against hostile root code.

The independent simulator uses one private stream per scan, in replicate-major order. It checks paired rotation energy, per-frame vascular conservation and nonnegative normalized mixing. Each subject shares a schedule with 24 independently centered repeat runs. R01 combines short gaps and low noise, R02 six-frame gaps and storage, R03 high noise and persistence, R04 frequent spikes, R05 long transit and persistent motion, R06 high carry and tone persistence, R07 long gaps and maximum saturation, R08 maximum movement noise and impulse rate, R09 strong diversion and R10 six-frame gaps with high partial volume. All rows include endpoint loss, whole-frame censoring, network outages and evolving hidden states.

Thirty scan checks cover shapes, finite float64 values, amplitude, basis projection, Pearson consistency, PSD, symmetry, diagonal and range. Six inclusive limits per row plus six pooled limits give 66 quantitative checks. Exact replay gives 97 checks in total. Each row has equal weight. The change axis squares edge differences before averaging over ordered network pairs. A first-sweep stop records ten scan checks and 66 lower-bound comparisons. A passing bound only means failure has not yet been proven. The contract defines valid inputs, so malformed data tests target candidate outputs and mutations.

## Native Docker trials with Harbor 0.28.0

| Agent | Reward | Exceptions | Verification s | Inside s | Peak bytes | Pass | Fail |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 0 | 52.861601 | 52.210128 | 1004982272 | 97 | 0 |
| nop | 0.0 | 0 | 7.829700 | 7.027170 | 764940288 | 0 | 1 |

The 600 s timeout is 11.35 times the native oracle verification duration. The inner limit is 570 s. Memory is sampled every 0.2 s against 1,879,048,192 bytes of anonymous plus shared memory with summed RSS fallback. Oracle memory headroom is 46.52%. Native receipts are in synth/b-verify-jobs under the task ID with oracle and nop suffixes.

## Private controls

| Control | Reward | Pass | Fail | Total | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 0 | 1 | 1 | 5.726605 | 765591552 |
| standalone-bypass | 0.0 | 0 | 1 | 1 | 4.673584 | 765423616 |
| static | 0.0 | 10 | 66 | 76 | 8.406327 | 796774400 |
| strong | 0.0 | 74 | 2 | 76 | 41.472075 | 849170432 |
| round2 | 0.0 | 31 | 45 | 76 | 29.746232 | 846094336 |
| round1 | 0.0 | 10 | 66 | 76 | 181.245731 | 1005875200 |
| mutation | 0.0 | 0 | 1 | 1 | 5.451590 | 768339968 |
| nonfinite | 0.0 | 0 | 1 | 1 | 9.365383 | 753512448 |
| tamper | 0.0 | 0 | 1 | 1 | 0.315120 | 24915968 |

The bypass supplies an independent projection and Pearson script that the locked wrapper ignores. Static fits ridge regressions with nuisance columns and uses a library mean. Round 2 is byte-identical to the archived winning blind2/strong implementation. It fits the nonlinear scanner with 160 bounded L-BFGS-B iterations, Student residuals and state priors. It matches covariance moments across both rotations and propagates carry through centered profiles. Strong adds a second bounded fit of up to 180 iterations with inverse estimated spatial covariance regularized by 4% identity, then re-estimates recruitment and refines FC. Round 1 is an additional archived control. Mutation writes to the signal, nonfinite returns NaNs and tamper substitutes the fixed expert file.

To reproduce, build the task environment with the designated bmebench-b-bme-117-npjdigitalme-braincsd-a-hierarchic:verify tag and run bash b-controls/r3/run.sh strong round2 from this authoring directory. The first sweep uses indices 0, 3, …, 27. R03 and R08 correspond to indices 6 and 21. Divide each first-sweep error by √3 to reproduce its regime bound. Full-precision inputs to the comparisons are in the JSON receipts.

## Numeric audit

Headroom equals 100 × (1 − oracle / ceiling). Both control columns are rigorous lower bounds. Display rounding occurs after comparison.

| Family | Axis | Oracle | Ceiling | Headroom | Strong bound | Round 2 bound |
|---|---|---:|---:|---:|---:|---:|
| R01 | Retained | 0.0659386346 | 0.084857 | 22.2944% | 0.0532260435 | 0.0724882418 |
| R01 | Censored | 0.0870512028 | 0.109993 | 20.8575% | 0.0831290699 | 0.1172982369 |
| R01 | Run | 0.0129673954 | 0.017243 | 24.7962% | 0.0116325266 | 0.0150183145 |
| R01 | Windows | 0.0306953474 | 0.040268 | 23.7724% | 0.0262912576 | 0.0338771471 |
| R01 | Change | 0.0425282985 | 0.056392 | 24.5845% | 0.0365644479 | 0.0469102169 |
| R01 | Cohort | 0.0574099407 | 0.071359 | 19.5477% | 0.0507854040 | 0.0513236839 |
| R02 | Retained | 0.0741350394 | 0.092739 | 20.0606% | 0.0681496955 | 0.0941967626 |
| R02 | Censored | 0.1070912275 | 0.130980 | 18.2385% | 0.1050052427 | 0.1897069524 |
| R02 | Run | 0.0166624488 | 0.019770 | 15.7185% | 0.0159221992 | 0.0250784130 |
| R02 | Windows | 0.0387777968 | 0.046620 | 16.8215% | 0.0362875655 | 0.0575187619 |
| R02 | Change | 0.0540277236 | 0.064238 | 15.8944% | 0.0468648148 | 0.0795703692 |
| R02 | Cohort | 0.0586114197 | 0.074381 | 21.2011% | 0.0645415191 | 0.0637137579 |
| R03 | Retained | 0.0831036661 | 0.103249 | 19.5114% | 0.0770583496 | 0.1098338641 |
| R03 | Censored | 0.1044007191 | 0.128625 | 18.8333% | 0.1154828693 | 0.1602338804 |
| R03 | Run | 0.0173661626 | 0.020439 | 15.0342% | 0.0165825690 | 0.0240345696 |
| R03 | Windows | 0.0408688393 | 0.048271 | 15.3346% | 0.0388682591 | 0.0534525917 |
| R03 | Change | 0.0573970653 | 0.068019 | 15.6161% | 0.0543181514 | 0.0746997842 |
| R03 | Cohort | 0.0590282270 | 0.072084 | 18.1119% | 0.0803644273 | 0.0805956450 |
| R04 | Retained | 0.0711392748 | 0.089537 | 20.5476% | 0.0504263470 | 0.0807967229 |
| R04 | Censored | 0.0962125468 | 0.121608 | 20.8830% | 0.0829437704 | 0.1706252567 |
| R04 | Run | 0.0144595287 | 0.018484 | 21.7727% | 0.0117678282 | 0.0201400471 |
| R04 | Windows | 0.0346375816 | 0.043597 | 20.5505% | 0.0280432112 | 0.0466706431 |
| R04 | Change | 0.0485406864 | 0.061078 | 20.5267% | 0.0387380560 | 0.0664165684 |
| R04 | Cohort | 0.0574852708 | 0.072203 | 20.3838% | 0.0484322810 | 0.0479760525 |
| R05 | Retained | 0.0729520055 | 0.092342 | 20.9980% | 0.0578441106 | 0.0869349256 |
| R05 | Censored | 0.0918722063 | 0.117768 | 21.9888% | 0.0888226516 | 0.1443993717 |
| R05 | Run | 0.0139838777 | 0.018600 | 24.8179% | 0.0123382161 | 0.0182045222 |
| R05 | Windows | 0.0332996173 | 0.043838 | 24.0394% | 0.0303765687 | 0.0422087600 |
| R05 | Change | 0.0473259021 | 0.061503 | 23.0511% | 0.0404008455 | 0.0592725561 |
| R05 | Cohort | 0.0584028563 | 0.073725 | 20.7828% | 0.0502571415 | 0.0503677674 |
| R06 | Retained | 0.0826649466 | 0.103311 | 19.9844% | 0.0701005500 | 0.1033008276 |
| R06 | Censored | 0.1037004903 | 0.132003 | 21.4408% | 0.1042874989 | 0.1742609717 |
| R06 | Run | 0.0174903037 | 0.021309 | 17.9206% | 0.0158072872 | 0.0247665560 |
| R06 | Windows | 0.0413833544 | 0.050539 | 18.1160% | 0.0383421043 | 0.0557274392 |
| R06 | Change | 0.0578341360 | 0.070240 | 17.6621% | 0.0508564162 | 0.0765173462 |
| R06 | Cohort | 0.0590970499 | 0.074753 | 20.9436% | 0.0601143654 | 0.0565091779 |
| R07 | Retained | 0.0823863009 | 0.103843 | 20.6626% | 0.0629516776 | 0.1074025685 |
| R07 | Censored | 0.1096817956 | 0.138907 | 21.0394% | 0.0819658034 | 0.2117611626 |
| R07 | Run | 0.0183415309 | 0.021922 | 16.3328% | 0.0139428763 | 0.0293997149 |
| R07 | Windows | 0.0422165828 | 0.051422 | 17.9017% | 0.0324735838 | 0.0641244405 |
| R07 | Change | 0.0587248495 | 0.071725 | 18.1250% | 0.0451058356 | 0.0856870050 |
| R07 | Cohort | 0.0597786523 | 0.073905 | 19.1142% | 0.0461956330 | 0.0461183261 |
| R08 | Retained | 0.0776379367 | 0.097822 | 20.6335% | 0.0771285243 | 0.0926473996 |
| R08 | Censored | 0.1031572071 | 0.131128 | 21.3309% | 0.1229492330 | 0.1806341583 |
| R08 | Run | 0.0162760944 | 0.020290 | 19.7827% | 0.0184540937 | 0.0237628625 |
| R08 | Windows | 0.0386228324 | 0.048143 | 19.7748% | 0.0442578458 | 0.0531480739 |
| R08 | Change | 0.0536200742 | 0.067354 | 20.3907% | 0.0606730153 | 0.0726188157 |
| R08 | Cohort | 0.0582925609 | 0.074387 | 21.6361% | 0.0769385495 | 0.0760968413 |
| R09 | Retained | 0.0814829840 | 0.103086 | 20.9563% | 0.0658681730 | 0.1055699827 |
| R09 | Censored | 0.1023773942 | 0.132034 | 22.4613% | 0.0921872056 | 0.2067308816 |
| R09 | Run | 0.0170807589 | 0.021755 | 21.4858% | 0.0145373373 | 0.0288803404 |
| R09 | Windows | 0.0402729793 | 0.050823 | 20.7584% | 0.0338946338 | 0.0641693114 |
| R09 | Change | 0.0555942043 | 0.070901 | 21.5890% | 0.0482608750 | 0.0844402754 |
| R09 | Cohort | 0.0588145332 | 0.074811 | 21.3825% | 0.0579058651 | 0.0578411122 |
| R10 | Retained | 0.0803931149 | 0.100989 | 20.3942% | 0.0599902377 | 0.1051400106 |
| R10 | Censored | 0.1084231569 | 0.138757 | 21.8611% | 0.0990163924 | 0.2034280418 |
| R10 | Run | 0.0164950077 | 0.021165 | 22.0647% | 0.0130926834 | 0.0231369041 |
| R10 | Windows | 0.0394111203 | 0.050365 | 21.7490% | 0.0306809804 | 0.0565682848 |
| R10 | Change | 0.0557650366 | 0.070440 | 20.8333% | 0.0446990743 | 0.0802610733 |
| R10 | Cohort | 0.0593598780 | 0.073424 | 19.1547% | 0.0495619537 | 0.0495619522 |
| Pooled | Retained | 0.0773848133 | 0.097396 | 20.5462% | 0.0648593821 | 0.0965744278 |
| Pooled | Censored | 0.1016392240 | 0.128484 | 20.8935% | 0.0985167422 | 0.1781419822 |
| Pooled | Run | 0.0161959016 | 0.020154 | 19.6393% | 0.0145674544 | 0.0236240403 |
| Pooled | Windows | 0.0381922830 | 0.047528 | 19.6426% | 0.0343533013 | 0.0535096790 |
| Pooled | Change | 0.0533731917 | 0.066383 | 19.5981% | 0.0471654981 | 0.0735385109 |
| Pooled | Cohort | 0.0586324970 | 0.073515 | 20.2442% | 0.0596250472 | 0.0591106868 |
