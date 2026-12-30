# Role B independent verification

**Needs Role A repair.** The oracle failed three limits in the two protocols with the most motion. A fourth result passed with insufficient margin. All 60 batches passed physical checks. No public files or solution files were changed.

## Native Harbor 0.28.0 and controls

The first two rows are native Docker trials in the shared main container, both with zero exceptions. Their times use Harbor's verifier timestamps. Other rows use grader time from offline two-CPU containers. Memory is sampled aggregate RSS in bytes, including the grader. Zero indicates rejection before sampling.

| Run | Reward | Pass | Fail | Seconds | Peak RSS |
|---|---:|---:|---:|---:|---:|
| oracle | 0.0 | 137 | 3 | 43.340774 | 619126784 |
| nop | 0.0 | 0 | 1 | 0.474164 | 0 |
| manual nop | 0.0 | 0 | 1 | 0.000405 | 0 |
| manual standalone-bypass | 0.0 | 2 | 138 | 7.080094 | 165888000 |
| manual naive | 0.0 | 62 | 78 | 6.011818 | 196440064 |
| manual invalid | 0.0 | 2 | 138 | 4.938675 | 182448128 |
| manual strong | 0.0 | 98 | 42 | 37.604888 | 618094592 |

The 600 s timeout exceeds four times 43.340774 s (173.363096 s). The starter fails immediately on the first unchanged extension. The standalone solver has no pipeline hooks. The NaN control fails validation. The static prior estimator passes replay but misses every numerical limit. I reused the private independent controls from the preceding repair review, adding an empty-selection guard to the strong control and a separate malformed-output control. No archived round winner was identified.

The strong solver fits two gamma pulses after robust panel selection, interpolates missing data, iteratively inverts the detector mixing, then uses 13 damped robust Gauss–Newton iterations per region with both resets, vascular contamination, fractional delays, drift and log-prior fusion. It completed all batches and failed 42 of 78 limits across all six axes.

## Independent design

All eleven public hashes matched. The public files contain the required institutional MIT attribution and no prohibited paper, personal or machine identifiers. The authorized ARM64 physics-robotics base defaults to root. The task retains the upstream pressure and compartment dynamics. After freezing the independent generator and grader I compared the equations to the scalar upstream models at commit 771c25bea63457ec9bb53e37e1c31a7c3f157e16. The earlier verifier was moved aside unread. The final manifest includes a post-freeze shell cleanup adjustment to restore log directory permissions. The workloads and thresholds stayed frozen.

The 140 checks comprise source integrity, 60 batch validations, one aggregate resource check and 13 sets of six limits. Each batch runs from clean copies of five sources under a distinct unprivileged UID. A call monitor checks pipeline and model execution. The parent reads fixed-size float64 output, checks bounds, normalization, positivity and central volume identity, and reconstructs every time step independently with expm1. Input mutation is checked inside the worker. The checks do not constitute a security sandbox. RSS is sampled and can double-count shared pages or miss short spikes. The CPU task has no GPU, causality or malformed acquisition requirement. A private cross-check over all 60 batches and opposite parameter corners gave maximum errors of 7.11e-15 for states and 1.14e-13 for maps.

Every protocol includes delayed vessel decoys, spikes, contiguous hypoperfusion, noisy priors, two-branch delivery, oscillating blood fraction, baseline drift, time-varying asymmetric detector mixing, three-frame motion excursions and missing observations. Five batches per row each contain 36 strips of 32 regions. Width varies by ±0.32 s around the listed center.

| Regime | dt | Resets | Noise | Mean interior side weight | Dropout | Motion | Blood level | Width |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.0 | 0, 3.0, 1.6 | 0.0016 | 0.085 | 0.04 | 0.08 | 0.1 | 1.35 |
| 2 | 0.85 | 0.18, 2.4, 3.1 | 0.002 | 0.105 | 0.06 | 0.12 | 0.16 | 1.65 |
| 3 | 0.95 | 0, 3.6, 0.8 | 0.0012 | 0.07 | 0.02 | 0.06 | 0.07 | 1.55 |
| 4 | 0.8 | 0.04, 3.0, 2.0 | 0.0017 | 0.11 | 0.06 | 0.14 | 0.21 | 1.15 |
| 5 | 1.0 | 0.1, 3.5, 1.0 | 0.0012 | 0.06 | 0.05 | 0.09 | 0.05 | 1.85 |
| 6 | 0.9 | 0, 4.0, 2.5 | 0.001 | 0.055 | 0.03 | 0.05 | 0.14 | 1.4 |
| 7 | 0.85 | 0.16, 2.6, 1.2 | 0.002 | 0.13 | 0.07 | 0.15 | 0.18 | 1.6 |
| 8 | 1.0 | 0, 3.3, 2.0 | 0.0015 | 0.09 | 0.04 | 0.11 | 0.09 | 1.7 |
| 9 | 0.8 | 0.2, 2.2, 3.0 | 0.0027 | 0.145 | 0.1 | 0.28 | 0.2 | 1.45 |
| 10 | 0.95 | 0.05, 3.7, 1.5 | 0.0013 | 0.08 | 0.05 | 0.09 | 0.12 | 1.8 |
| 11 | 0.9 | 0, 3.8, 2.8 | 0.001 | 0.065 | 0.035 | 0.06 | 0.17 | 1.3 |
| 12 | 1.0 | 0.22, 2.4, 0.95 | 0.0026 | 0.135 | 0.09 | 0.24 | 0.08 | 1.65 |

## Accuracy and repair targets

Margin is 100 × (1 − oracle / ceiling). The repair target is 85% of each ceiling. Values below are unrounded float representations except percentages.

| Regime | Axis | Oracle | Strong | Ceiling | Margin | Repair target |
|---|---|---:|---:|---:|---:|---:|
| Pool | Passage | 0.00877316453263195 | 0.025339261143335207 | 0.013232 | 33.697% | 0.0112472 |
| Pool | Transit | 0.009571100580617754 | 0.023573628909264597 | 0.016052 | 40.374% | 0.0136442 |
| Pool | Storage | 0.009540446912451948 | 0.029649706736694453 | 0.021833 | 56.303% | 0.01855805 |
| Pool | Arrival | 0.0423834185959277 | 0.13955563389241007 | 0.053913 | 21.386% | 0.04582605 |
| Pool | Response | 0.016262452346769717 | 0.046625105804500994 | 0.032627 | 50.156% | 0.02773295 |
| Pool | Flow | 0.06169313937759522 | 0.06738603976711643 | 0.077381 | 20.274% | 0.06577385 |
| 1 | Passage | 0.006275896447043003 | 0.014934016715175361 | 0.012791 | 50.935% | 0.01087235 |
| 1 | Transit | 0.006805565287408827 | 0.011415749739421732 | 0.012542 | 45.738% | 0.0106607 |
| 1 | Storage | 0.006493736286148757 | 0.015172386285687182 | 0.016413 | 60.435% | 0.01395105 |
| 1 | Arrival | 0.03202939797042555 | 0.08595500975617347 | 0.050682 | 36.803% | 0.0430797 |
| 1 | Response | 0.011076860986037296 | 0.023503354256216465 | 0.022046 | 49.756% | 0.0187391 |
| 1 | Flow | 0.06055126639391959 | 0.06122862903764674 | 0.076394 | 20.738% | 0.0649349 |
| 2 | Passage | 0.0072187408445919445 | 0.021494257015728095 | 0.013474 | 46.425% | 0.0114529 |
| 2 | Transit | 0.009137241827446121 | 0.019459563258945 | 0.018477 | 50.548% | 0.01570545 |
| 2 | Storage | 0.010149351112844766 | 0.02842419644211861 | 0.027355 | 62.898% | 0.02325175 |
| 2 | Arrival | 0.035398501589726045 | 0.12283154506605602 | 0.056948 | 37.841% | 0.0484058 |
| 2 | Response | 0.0150439790447702 | 0.03851151971660731 | 0.040164 | 62.544% | 0.0341394 |
| 2 | Flow | 0.060602126808617304 | 0.06333009640936686 | 0.077405 | 21.708% | 0.06579425 |
| 3 | Passage | 0.00496524120571709 | 0.00835297815175178 | 0.010861 | 54.284% | 0.00923185 |
| 3 | Transit | 0.0061500193661079405 | 0.008422957351362836 | 0.010928 | 43.722% | 0.0092888 |
| 3 | Storage | 0.004854831138189959 | 0.008188679275040295 | 0.012843 | 62.199% | 0.01091655 |
| 3 | Arrival | 0.028252321961568815 | 0.052888872251343845 | 0.049727 | 43.185% | 0.04226795 |
| 3 | Response | 0.008803843738138454 | 0.01395634645324335 | 0.020957 | 57.991% | 0.01781345 |
| 3 | Flow | 0.061258086589867124 | 0.06150909204540948 | 0.076496 | 19.920% | 0.0650216 |
| 4 | Passage | 0.009317322167518538 | 0.028576900894617452 | 0.014713 | 36.673% | 0.01250605 |
| 4 | Transit | 0.010137899319344192 | 0.025029935419576994 | 0.016282 | 37.736% | 0.0138397 |
| 4 | Storage | 0.010983530225357153 | 0.0327958427653012 | 0.022785 | 51.795% | 0.01936725 |
| 4 | Arrival | 0.03046436519116018 | 0.11154241047921407 | 0.048693 | 37.436% | 0.04138905 |
| 4 | Response | 0.01668583302622695 | 0.04596232124005716 | 0.030475 | 45.247% | 0.02590375 |
| 4 | Flow | 0.061447268817141035 | 0.06645147590613434 | 0.077418 | 20.629% | 0.0658053 |
| 5 | Passage | 0.0065487295326481345 | 0.010020334078672944 | 0.009687 | 32.397% | 0.00823395 |
| 5 | Transit | 0.007304500085149841 | 0.009737758152223289 | 0.015074 | 51.542% | 0.0128129 |
| 5 | Storage | 0.005296478424184976 | 0.009913081740009823 | 0.016584 | 68.063% | 0.0140964 |
| 5 | Arrival | 0.04152243224252723 | 0.07224624225983303 | 0.053083 | 21.778% | 0.04512055 |
| 5 | Response | 0.010840272709610483 | 0.017107399869569606 | 0.026137 | 58.525% | 0.02221645 |
| 5 | Flow | 0.061204900544516015 | 0.06142683013844964 | 0.076359 | 19.846% | 0.06490515 |
| 6 | Passage | 0.004823868738131099 | 0.006435910206460007 | 0.010809 | 55.372% | 0.00918765 |
| 6 | Transit | 0.005731101772947172 | 0.006668372556399692 | 0.010746 | 46.668% | 0.0091341 |
| 6 | Storage | 0.004639137517338744 | 0.006997978902853206 | 0.012645 | 63.312% | 0.01074825 |
| 6 | Arrival | 0.020495314212794075 | 0.03052745078813741 | 0.039024 | 47.480% | 0.0331704 |
| 6 | Response | 0.007406084484570349 | 0.009487716125761204 | 0.016919 | 56.226% | 0.01438115 |
| 6 | Flow | 0.06128278818931737 | 0.06089792622668322 | 0.076271 | 19.651% | 0.06483035 |
| 7 | Passage | 0.009351590330071026 | 0.03411249218134998 | 0.013359 | 29.998% | 0.01135515 |
| 7 | Transit | 0.010295414572409463 | 0.03372563870285605 | 0.020951 | 50.860% | 0.01780835 |
| 7 | Storage | 0.01156696636541383 | 0.04263278339400489 | 0.027227 | 57.517% | 0.02314295 |
| 7 | Arrival | 0.04213061785017151 | 0.1784600908233017 | 0.056786 | 25.808% | 0.0482681 |
| 7 | Response | 0.02034490439089242 | 0.06985107889751685 | 0.041902 | 51.446% | 0.0356167 |
| 7 | Flow | 0.06142696754543938 | 0.0709254786020886 | 0.078801 | 22.048% | 0.06698085 |
| 8 | Passage | 0.00700574678400073 | 0.016683851013055407 | 0.013371 | 47.605% | 0.01136535 |
| 8 | Transit | 0.008147953026488325 | 0.01382322306176765 | 0.013201 | 38.278% | 0.01122085 |
| 8 | Storage | 0.006170477538009957 | 0.01613685562576761 | 0.016739 | 63.137% | 0.01422815 |
| 8 | Arrival | 0.041340753050796965 | 0.10873299839022132 | 0.055192 | 25.096% | 0.0469132 |
| 8 | Response | 0.011845808499110095 | 0.025810246429271655 | 0.024461 | 51.573% | 0.02079185 |
| 8 | Flow | 0.0610843755191192 | 0.0618752111744699 | 0.07605 | 19.679% | 0.0646425 |
| 9 | Passage | 0.02188516537226358 | 0.07746903066807792 | 0.021587 | -1.381% | 0.01834895 |
| 9 | Transit | 0.021615405734505308 | 0.0757081339849075 | 0.027485 | 21.356% | 0.02336225 |
| 9 | Storage | 0.025626584411772207 | 0.09831946205909728 | 0.043235 | 40.727% | 0.03674975 |
| 9 | Arrival | 0.09028206288460831 | 0.3843192313762718 | 0.074068 | -21.891% | 0.0629578 |
| 9 | Response | 0.04059826492569054 | 0.1433855081651895 | 0.068669 | 40.878% | 0.05836865 |
| 9 | Flow | 0.06564129399231271 | 0.093899288946438 | 0.079629 | 17.566% | 0.06768465 |
| 10 | Passage | 0.005803707389736042 | 0.010699889336719004 | 0.010788 | 46.202% | 0.0091698 |
| 10 | Transit | 0.007537806751183984 | 0.010896215755985468 | 0.013263 | 43.167% | 0.01127355 |
| 10 | Storage | 0.005599684458923397 | 0.011599670830878385 | 0.014817 | 62.208% | 0.01259445 |
| 10 | Arrival | 0.0335062742818924 | 0.06962340902603925 | 0.051117 | 34.452% | 0.04344945 |
| 10 | Response | 0.010401191959957253 | 0.01882078979929008 | 0.02168 | 52.024% | 0.018428 |
| 10 | Flow | 0.06123586237154695 | 0.06111466659350796 | 0.077659 | 21.148% | 0.06601015 |
| 11 | Passage | 0.005352676119994995 | 0.0077532791597619 | 0.009246 | 42.108% | 0.0078591 |
| 11 | Transit | 0.005730020574730635 | 0.008898718345228575 | 0.010623 | 46.060% | 0.00902955 |
| 11 | Storage | 0.005460916407666448 | 0.008805418606315433 | 0.013903 | 60.721% | 0.01181755 |
| 11 | Arrival | 0.021823142578988826 | 0.033564157594661755 | 0.038638 | 43.519% | 0.0328423 |
| 11 | Response | 0.007756861983108021 | 0.011725844664674783 | 0.020036 | 61.285% | 0.0170306 |
| 11 | Flow | 0.06051903950619204 | 0.0613631195454029 | 0.077069 | 21.474% | 0.06550865 |
| 12 | Passage | 0.016729289459867205 | 0.0675381942986526 | 0.018102 | 7.583% | 0.0153867 |
| 12 | Transit | 0.01626027864969124 | 0.05909728058250041 | 0.023047 | 29.447% | 0.01958995 |
| 12 | Storage | 0.017643669063573196 | 0.07681012491325948 | 0.037455 | 52.894% | 0.03183675 |
| 12 | Arrival | 0.09135583933647252 | 0.42397618889766714 | 0.073003 | -25.140% | 0.06205255 |
| 12 | Response | 0.03434552241312455 | 0.14137914403661392 | 0.058082 | 40.867% | 0.0493697 |
| 12 | Flow | 0.06406369625315393 | 0.08461066257979981 | 0.079018 | 18.925% | 0.0671653 |

## Reproduction and diagnosis

From the repository root set `id=bme-137-miccai-hemopic-a-physics-informed` and `b=authoring/$id/b-controls`. Run the following commands. Native replay replaces both named jobs under `synth/b-verify-jobs`.

```bash
bash "$b/native.sh"
bash "$b/run.sh" nop standalone-bypass naive invalid strong
bash "$b/witness.sh"
docker rmi -f bmebench-b-$id:verify || true
```

Use zero-based generator arguments and strip/region indices. The RNG seed is [781653, i, j]. Full witnesses are in `b-controls/witness.log`.

* In batch(8,0), strip 22 region 16, lag 7, the true (d,s) is (1.98436595667, 0.08558884531). The oracle returns (0.02, 0.71997569137), giving 1.981073573 s arrival error. Just 47 of 1,152 regions with error above 0.5 s contribute 39.29% of batch arrival error.
* In batch(11,0), strip 11 region 4, lag 2, truth is (5.22597895406, 0.80381764710). The oracle returns (2.08310639087, 0.91), giving 2.930507857 s error. The 36 regions above 0.5 s contribute 38.31%.

Both examples hit internal optimization bounds. Investigate competing direct and delayed branch fits under coherent motion. Try multiple delay and fraction initializations for uncertain regions and compare robust joint residuals across both runs and neighboring detector rows. Check all four repair targets above on fresh native replay. The earlier zero-reset and volume-bound failures did not recur.
