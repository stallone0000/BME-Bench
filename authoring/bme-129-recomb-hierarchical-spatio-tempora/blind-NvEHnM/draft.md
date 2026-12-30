# Independent fMRI archive verification

**Return to Role A.** The native oracle scored 0.0. It passed the physical and interface checks on all twelve records but exceeded four numerical limits. The high-gap run failed Short and Change. The slow run failed System, and pooled System also failed. Across the 78 comparisons, 12 have less than 15% oracle headroom, including the four failures. The lowest margin is -18.6109%.

## Execution and controls

Harbor 0.28.0 ran one Docker trial per agent with zero exceptions. Oracle verification took 48.672003 s and nop took 8.428461 s. The 600 s timeout covers 12.327 times oracle verification. The separate 3 GiB offline oracle replay reproduced every result and score. The native jobs are in `synth/b-verify-jobs/bme-129-recomb-hierarchical-spatio-tempora-{oracle,nop}`. Private evidence is in `blind-NvEHnM/`.

| Trial | Reward | Passed | Failed | Failed individual limits | Failed pooled limits | Peak bytes where recorded |
|---|---:|---:|---:|---:|---:|---:|
| native oracle | 0.0 | 87 | 4 | 3 | 1 | — |
| native nop | 0.0 | 1 | 90 | — | — | — |
| replay | 0.0 | 87 | 4 | 3 | 1 | 578412544 |
| nop | 0.0 | 1 | 90 | — | — | 319848448 |
| standalone | 0.0 | 13 | 78 | 72 | 6 | 418729984 |
| static | 0.0 | 13 | 78 | 72 | 6 | 419991552 |
| strong | 0.0 | 77 | 14 | 11 | 3 | 665440256 |
| round-1 | 0.0 | 25 | 66 | 60 | 6 | 462589952 |
| nonfinite | 0.0 | 1 | 90 | — | — | 322486272 |
| tamper | 0.0 | 0 | 1 | — | — | 301969408 |

Each full trial has one source check, twelve interface and physics checks, 72 individual limits and six pooled limits. Missing scores count as failed checks. A dash means no measurement. Source tampering stops evaluation at the first check.

* Standalone computes local sample correlations from neighboring means and returns constant motion. Static estimates packet directions from pilots with constant motion. Both ignore encoder measurements.
* Round-0 uses conditional Gaussian estimation and bounded optimization without polarity recovery. Round-1 reproduces the previous winning solver byte for byte, including its window function. Its sign search assumes half power before fitting the latent traces and motion. It fails on early, late, gaps, leak, drift, sparse, noise, weak, slow, switch.
* Strong extends the previous fit with a dictionary of 128 orientations at six motion levels through both nonlinear stages. It estimates temporal interference, checks proposed changes against the full scan, performs two sweeps of pair flips, then fits normalized QR contrasts and bounded powers with two L-BFGS-B passes. It fails on late, gaps, drift, slow.
* Nonfinite and tamper exercise malformed output and source authentication. The contract defines valid record inputs only.

## Construction and checks

All nine public digests matched. Inspection found no paper, account, host, private path or mirror disclosures. The authorized ARM64 neuro-signal image retains root. The hidden tests were written from public files and frozen in `blind-NvEHnM/frozen.sha256` before solution review. The previous tests are preserved separately. The vendored patch convolution, component partition, reverse, roll and rotary operations correspond to the local upstream checkout at f228c5b1ed92466d2a6ddc8c78f9a354dba9364c. The CPU scan is a frozen specialization. The verifier runs the authenticated instrument for both oriented acquisition and canonical scoring. The contract permits alternative inverse algorithms. It does not require a candidate-side forward call. Fork isolation and fixed-length numerical output protect the reference calculation from ordinary candidate bugs. Shared root execution still relies on the ban on inspecting grader files.

The generator in `tests/runs.py` uses NumPy seed 624179 + 101 times the zero-based regime index. It draws irregularly sampled Gaussian traces, mixes system and component sources, computes direct Pearson truth, adds calibrated leakage and motion, and applies pair signs before chronological encoding. Runs in order cover an early burst, late burst, fast oscillation, frequent gaps, high leakage, changing coupling, sparse retention, a broad strong burst, maximum activation noise, weak loading, slow coherent activity and a rapid coupling reversal. Row erasure and two-window retention dips are explicit in the table of parameters in the generator.

Each record uses a fresh process and encoder. Checks cover input preservation, CPU float64, shape, finite values, power, PSD, diagonal, symmetry, range, rank and centered scatter pooling at both widths. A 570 s guard and 50 ms cgroup memory sampling enforce resource bounds. Sampling can miss brief peaks. A separate cross-check (`crosscheck.py` and log) reconstructed all truths from normalized sample vectors and evaluated the ten system means by direct double-sided summation. Maximum error on perfect outputs was below 4e-16. The six error measures use equal regime weights and inclusive limits.

## Reproduction and repair

From the benchmark root run `bash authoring/bme-129-recomb-hierarchical-spatio-tempora/blind-NvEHnM/native.sh` to replace the two native jobs. For offline replay build the environment with tag `bmebench-b-bme-129-recomb-hierarchical-spatio-tempora:verify`, run `blind-NvEHnM/replay.sh` via bash from the root using its authoring path, then run `bash authoring/bme-129-recomb-hierarchical-spatio-tempora/b-controls/run.sh strong round-1`. Remove the manual image afterward. The shortest counterexamples are indices 3 and 10, seeds 624482 and 625189. For index 3, L=6 and W=5 give F=1. For index 10, L=W=6 and System is unscaled.

Recheck the oracle's within-packet estimates on long packets with censoring and strong shared activity. Retest the full suite after changes. The table gives the smallest ceiling consistent with 15% headroom for the measured oracle on each row, using error divided by 0.85. For shared Short and Change coefficients divide those local values by F before taking the maximum. These are diagnostic values. Preserve discrimination against both strong and archived strategies when recalibrating.

## Diagnostic calibration

For each shared coefficient the calculated floor below is the maximum oracle error divided by 0.85 and by the applicable scale. Each diagnostic ceiling is the larger of this floor and the current coefficient. Counts show how many comparisons would still reject the strong control at those ceilings. Re-evaluate on fresh seeds before adopting any changes.

| Axis | Current local coefficient | Local floor | Current pooled | Pooled floor | Strong local misses | Strong pooled miss |
|---|---:|---:|---:|---:|---:|---:|
| Short | 0.031 | 0.03816551536 | 0.0239 | 0.02791114979 | 1 | 1 |
| Archive | 0.0098 | 0.009546412415 | 0.00795 | 0.008005085293 | 1 | 0 |
| Change | 0.0365 | 0.04824916668 | 0.0289 | 0.03317221238 | 0 | 1 |
| System | 0.0144 | 0.02009407997 | 0.01006 | 0.01254239792 | 1 | 1 |
| Missing | 0.01428 | 0.01396750853 | 0.0115 | 0.01122848225 | 0 | 0 |
| Motion | 0.00308 | 0.003454420001 | 0.002425 | 0.002307049789 | 0 | 0 |

## All numerical comparisons

Margin equals 100 times (1 − oracle error / ceiling). Values use round-trip float precision. A negative margin fails the contract.

| Run | Metric | Oracle | Strong | Round-1 | Ceiling | Margin % | Ceiling for 15% |
|---|---|---:|---:|---:|---:|---:|---:|
| pooled | Short | 0.023724477325095663 | 0.029309567150100167 | 0.30408146168985245 | 0.0239 | 0.7344 | 0.02791114979423019 |
| pooled | Archive | 0.006804322499383846 | 0.0072803562699274675 | 0.15993348507668217 | 0.00795 | 14.4110 | 0.00800508529339276 |
| pooled | Change | 0.02819638052373886 | 0.033250170454853734 | 0.28525254433366587 | 0.0289 | 2.4347 | 0.03317221238086925 |
| pooled | System | 0.01066103823371794 | 0.012678471325888405 | 0.15078844237126998 | 0.01006 | -5.9745 | 0.012542397922021107 |
| pooled | Missing | 0.009544209916103923 | 0.009842179391006475 | 0.3168905672213704 | 0.0115 | 17.0069 | 0.01122848225423991 |
| pooled | Motion | 0.001960992320769887 | 0.0020287582504115304 | 0.06834864677586372 | 0.002425 | 19.1343 | 0.0023070497891410436 |
| early | Short | 0.01891177466307697 | 0.02060474556026315 | 0.11139971721120584 | 0.029759999999999998 | 36.4524 | 0.022249146662443497 |
| early | Archive | 0.006578755871941382 | 0.006660574432560175 | 0.057542105948607945 | 0.0098 | 32.8698 | 0.0077397127905192735 |
| early | Change | 0.02261693173478679 | 0.02436828987090739 | 0.12126369720632939 | 0.035039999999999995 | 35.4540 | 0.026608154982102106 |
| early | System | 0.008318761766395049 | 0.007950820158974406 | 0.03168240264535476 | 0.0144 | 42.2308 | 0.009786778548700059 |
| early | Missing | 0.009107607345294824 | 0.00920887164856662 | 0.07892172418676918 | 0.01428 | 36.2212 | 0.010714832170935088 |
| early | Motion | 0.0029362570012402517 | 0.002981022660410598 | 0.010953526205005054 | 0.00308 | 4.6670 | 0.00345442000145912 |
| late | Short | 0.03002742712332652 | 0.050405887321505125 | 0.3807250653598409 | 0.0372 | 19.2811 | 0.03532638485097238 |
| late | Archive | 0.008114450553145748 | 0.010899042337758905 | 0.19386028627156307 | 0.0098 | 17.1995 | 0.009546412415465586 |
| late | Change | 0.030935117866182277 | 0.04961984910414731 | 0.37505970400047456 | 0.0438 | 29.3719 | 0.03639425631315562 |
| late | System | 0.011569434161833836 | 0.01594112914794227 | 0.18579109151521989 | 0.0144 | 19.6567 | 0.01361109901392216 |
| late | Missing | 0.00904101808343889 | 0.010666581618296075 | 0.4607894576313244 | 0.01428 | 36.6875 | 0.010636491862869284 |
| late | Motion | 0.001887927669306765 | 0.002095786596308904 | 0.08028077102945923 | 0.00308 | 38.7036 | 0.0022210913756550176 |
| fast | Short | 0.016923690019847754 | 0.01876478290572685 | 0.018395717302899732 | 0.0372 | 54.5062 | 0.019910223552762063 |
| fast | Archive | 0.00655179454933465 | 0.006765554357838629 | 0.006713627069100962 | 0.0098 | 33.1450 | 0.00770799358745253 |
| fast | Change | 0.020176394328383366 | 0.022397627065037593 | 0.02201061855456345 | 0.0438 | 53.9352 | 0.02373693450398043 |
| fast | System | 0.008189350141317286 | 0.009317772800040335 | 0.009137616820554506 | 0.0144 | 43.1295 | 0.009634529578020336 |
| fast | Missing | 0.009435838385673941 | 0.00972940166532956 | 0.009651747583776392 | 0.01428 | 33.9227 | 0.01110098633608699 |
| fast | Motion | 0.001956938394682735 | 0.002010224096654051 | 0.0020149087857355033 | 0.00308 | 36.4630 | 0.0023022804643326295 |
| gaps | Short | 0.03244068805733985 | 0.03420086514453833 | 0.4248370784422056 | 0.031 | -4.6474 | 0.038165515361576294 |
| gaps | Archive | 0.007695948257932561 | 0.0077676688178221695 | 0.217757079229623 | 0.0098 | 21.4699 | 0.009054056774038307 |
| gaps | Change | 0.04101179168010106 | 0.04236986179150674 | 0.4043774068854204 | 0.0365 | -12.3611 | 0.04824916668247183 |
| gaps | System | 0.014341189313287823 | 0.0155168790663779 | 0.2479857363739808 | 0.0144 | 0.4084 | 0.01687198742739744 |
| gaps | Missing | 0.011872382248689448 | 0.012154190596707531 | 0.3969658737415855 | 0.01428 | 16.8601 | 0.013967508527869939 |
| gaps | Motion | 0.002619364271643733 | 0.0025660694585219906 | 0.08458407014495081 | 0.00308 | 14.9557 | 0.0030816050254632156 |
| leak | Short | 0.016625506946653445 | 0.01683089309606539 | 0.24683795475735712 | 0.029759999999999998 | 44.1347 | 0.019559419937239347 |
| leak | Archive | 0.005563508962408816 | 0.0055789972032242105 | 0.1502948594270271 | 0.0098 | 43.2295 | 0.00654530466165743 |
| leak | Change | 0.021189843079954262 | 0.021422734516679063 | 0.2305774955346447 | 0.035039999999999995 | 39.5267 | 0.024929227152887368 |
| leak | System | 0.008219802527456596 | 0.008358957851065314 | 0.11851622904194253 | 0.0144 | 42.9180 | 0.00967035591465482 |
| leak | Missing | 0.0075136811891344715 | 0.007608109883984092 | 0.2949528126044214 | 0.01428 | 47.3832 | 0.008839624928393497 |
| leak | Motion | 0.0015354948879116852 | 0.0016112663878047211 | 0.06347818904618013 | 0.00308 | 50.1463 | 0.0018064645740137474 |
| drift | Short | 0.019037511390876352 | 0.028387672410104092 | 0.43365840225773894 | 0.04464 | 57.3532 | 0.022397072224560416 |
| drift | Archive | 0.005476258848179032 | 0.006360345045086811 | 0.2043893933724998 | 0.0098 | 44.1198 | 0.00644265746844592 |
| drift | Change | 0.022691397847653467 | 0.03156273565726999 | 0.3829411300445854 | 0.052559999999999996 | 56.8276 | 0.02669576217370996 |
| drift | System | 0.00938352704965632 | 0.015112934763555408 | 0.1969051554456896 | 0.0144 | 34.8366 | 0.011039443587830966 |
| drift | Missing | 0.008373220364907246 | 0.009077155538136468 | 0.4467152891444368 | 0.01428 | 41.3640 | 0.009850847488126173 |
| drift | Motion | 0.0018622951900510345 | 0.002049131521031652 | 0.09217501036678845 | 0.00308 | 39.5359 | 0.0021909355177070996 |
| sparse | Short | 0.02581082348333931 | 0.025948249822462507 | 0.21165077862032727 | 0.031 | 16.7393 | 0.03036567468628154 |
| sparse | Archive | 0.006755661088728717 | 0.006733952217481388 | 0.08044242607663876 | 0.0098 | 31.0647 | 0.007947836574974962 |
| sparse | Change | 0.030828594257435622 | 0.030962781478108433 | 0.23894987309013518 | 0.0365 | 15.5381 | 0.036268934420512496 |
| sparse | System | 0.012374692849789534 | 0.012463239292883862 | 0.11335873074884353 | 0.0144 | 14.0646 | 0.014558462176222982 |
| sparse | Missing | 0.010525856449405811 | 0.010453528531885565 | 0.16320406415690494 | 0.01428 | 26.2895 | 0.012383360528712719 |
| sparse | Motion | 0.002100755916145764 | 0.00203291726147551 | 0.05909078299272077 | 0.00308 | 31.7936 | 0.002471477548406781 |
| burst | Short | 0.018599682413738942 | 0.01884909621505388 | 0.01887919005319873 | 0.0372 | 50.0009 | 0.02188197931028111 |
| burst | Archive | 0.006218754135910532 | 0.006206603416036803 | 0.006216978439126169 | 0.0098 | 36.5433 | 0.007316181336365332 |
| burst | Change | 0.02213216508768471 | 0.022503569838842885 | 0.022565712537392747 | 0.0438 | 49.4699 | 0.02603784127962907 |
| burst | System | 0.008373264232139885 | 0.00843518518439095 | 0.008440071674230725 | 0.0144 | 41.8523 | 0.00985089909663516 |
| burst | Missing | 0.008783663743431588 | 0.008780170827720297 | 0.00878464068426735 | 0.01428 | 38.4897 | 0.010333722051095985 |
| burst | Motion | 0.0016756468272680204 | 0.0016405225785580677 | 0.0016061069213505834 | 0.00308 | 45.5959 | 0.0019713492085506124 |
| noise | Short | 0.017783616284662265 | 0.018050878237213058 | 0.3415352047913039 | 0.024800000000000003 | 28.2919 | 0.020921901511367372 |
| noise | Archive | 0.007522462180783494 | 0.007582279143827536 | 0.20640062354008926 | 0.0098 | 23.2402 | 0.00884995550680411 |
| noise | Change | 0.021432888279176786 | 0.021729651914924465 | 0.3104914711387202 | 0.0292 | 26.5997 | 0.025215162681384455 |
| noise | System | 0.009201291271640818 | 0.009370833496760768 | 0.17841622241966387 | 0.0144 | 36.1021 | 0.01082504855487155 |
| noise | Missing | 0.010987713893414146 | 0.011036199613889564 | 0.39855538401004126 | 0.01428 | 23.0552 | 0.012926722227546055 |
| noise | Motion | 0.001812288852452583 | 0.0017830994533897528 | 0.06834080487198275 | 0.00308 | 41.1595 | 0.0021321045322971566 |
| weak | Short | 0.027706922202559076 | 0.031192301987552816 | 0.5075815354110651 | 0.0372 | 25.5190 | 0.032596379061834206 |
| weak | Archive | 0.007268472189507202 | 0.007504216212924394 | 0.2810992602118799 | 0.0098 | 25.8319 | 0.008551143752361415 |
| weak | Change | 0.035306743452549506 | 0.040557005946839225 | 0.4420171842000422 | 0.0438 | 19.3910 | 0.04153734523829354 |
| weak | System | 0.008342496571251983 | 0.009525561540574358 | 0.2348356413332668 | 0.0144 | 42.0660 | 0.009814701848531745 |
| weak | Missing | 0.009712368205386061 | 0.009892266077147336 | 0.5120674861941059 | 0.01428 | 31.9862 | 0.011426315535748308 |
| weak | Motion | 0.0009399209604367743 | 0.001010508818492612 | 0.11700388242475135 | 0.00308 | 69.4831 | 0.0011057893652197345 |
| slow | Short | 0.03253997790100231 | 0.04508967788138889 | 0.17443395185076033 | 0.0372 | 12.5269 | 0.038282326942355664 |
| slow | Archive | 0.005342840994052615 | 0.0059773322576490776 | 0.07044222964371144 | 0.0098 | 45.4812 | 0.006285695287120724 |
| slow | Change | 0.03651987619551111 | 0.04816252843654502 | 0.17807969358865522 | 0.0438 | 16.6213 | 0.04296456023001307 |
| slow | System | 0.017079967975762122 | 0.02270259469129765 | 0.10677432137619006 | 0.0144 | -18.6109 | 0.020094079971484848 |
| slow | Missing | 0.008691360531784983 | 0.009027659591571627 | 0.13192239470984324 | 0.01428 | 39.1361 | 0.010225130037394097 |
| slow | Motion | 0.0019741389029381148 | 0.0023063025044437703 | 0.04977218140352242 | 0.00308 | 35.9046 | 0.002322516356397782 |
| switch | Short | 0.019035150176581816 | 0.01928396960681889 | 0.26934444429634435 | 0.029759999999999998 | 36.0378 | 0.022394294325390373 |
| switch | Archive | 0.007815990678443838 | 0.007861381080935911 | 0.14537946917632408 | 0.0098 | 20.2450 | 0.009195283151110397 |
| switch | Change | 0.023218296671757788 | 0.023604283144861783 | 0.275926226420653 | 0.035039999999999995 | 33.7377 | 0.027315643143244455 |
| switch | System | 0.007953454417546336 | 0.008079588554892953 | 0.10781127223355555 | 0.0144 | 44.7677 | 0.009357005197113338 |
| switch | Missing | 0.009659915192938968 | 0.009677708444145675 | 0.2776283211642804 | 0.01428 | 32.3535 | 0.011364606109339963 |
| switch | Motion | 0.0014688141870492241 | 0.0015319922515549202 | 0.07400868929035344 | 0.00308 | 52.3112 | 0.0017280166906461461 |
