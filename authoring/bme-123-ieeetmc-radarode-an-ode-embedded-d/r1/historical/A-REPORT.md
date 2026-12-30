# Paired chest sensing and ECG reconstruction

## Reproduction and repair

Replay of the original solution against the verified blind3 manifest reproduced the four shortfalls. The simulator, all 108 recordings, fixed source files, ordinal matching, readout and per-record metrics are unchanged. The reference now uses curvature-weighted robust harmonic regression across beats to estimate viewing angle from the two packet likelihoods. Frequency, phase and amplitude come from the recording. A poor periodic fit falls back to locally smooth orientation. There is no access to truth, seed or regime. The estimates improve all five pooled errors on the original data.

The decoder estimates receiver variances and common motion from quiet data, downweights short bursts and scores fractional packet shifts with time-dependent precision matrices. Count-constrained path selection links primary and closure evidence. The second head separates delayed returns from the closure by alternating subtraction and refitting, estimates shared orientation, then converts the two amplitudes and lag into contraction, duration and electrical timing. The fixed numerical readout applies the upstream parameter conversion, signed phase offsets and 199 Euler updates to each initial state. The verifier renders both estimate and truth. Interval-dependent interpolation couples adjacent beats and short intervals increase sensitivity to timing in the voltage trace.

The original upstream bodies and shipped implementation yielded bitwise identical 81 by 200 trajectories in Docker. Batching independent ODE rows by regime reproduced every original per-record measurement and corruption check exactly. See repair3/equivalence.log, before and batch_check. Source prefixes and fixed modules are verified before two PyTorch heads run in an unprivileged child per record. Only their dense output goes back to the parent. Arbitrary native code is outside the protection provided by Python audit hooks.

## Calibration

The first trial improved the fast-rate mean to 0.0133104 mV, still above the old 15% target. We recalibrated both sets of ceilings, retaining the pooled ECG ceiling. Weak coupling on a second seed set informed the final regime ceilings. To protect individual beats we tightened the maximum timing error from 16 to 5.25 ms and peak discrepancy from 16% to 6.5%. Separation remains 450 ms. These are engineering tolerances for a calibrated phantom. No patient performance is implied.

The dev suite uses Role B’s 905017. The fresh calibration suite uses 76132941. The holdout uses 319765807, selected after calibration. Only the seed changes. Each suite has 12 regimes of nine recordings with 32 beats each. The table uses ms for R, RR and T and mV for wave and cycle. Margins equal 100 times one minus error divided by limit. Each regime shares the same five caps, so the binding regime for each metric is the row with the largest error. Easier rows have additional room.

| Axis | Old limit | Old oracle | New limit | Dev | Fresh | Holdout | Strong |
|---|---|---|---|---|---|---|---|
| tachy/wave | 0.015 | 0.0135724065 (9.517%) | 0.0164 | 0.0133104215 (18.839%) | 0.0125119732 (23.707%) | 0.0119894089 (26.894%) | 0.0144811401 |
| pooled/R | 0.79 | 0.683983606 (13.420%) | 0.83 | 0.661364378 (20.318%) | 0.677880562 (18.328%) | 0.661793163 (20.266%) | 0.825336613 |
| pooled/RR | 1.1 | 0.931664742 (15.303%) | 1.15 | 0.921487339 (19.871%) | 0.928113704 (19.294%) | 0.928937691 (19.223%) | 1.10281683 |
| pooled/T | 0.975 | 0.837655241 (14.087%) | 1.01 | 0.811407999 (19.663%) | 0.812764306 (19.528%) | 0.805849706 (20.213%) | 1.00771379 |
| pooled/wave | 0.0116 | 0.00969289413 (16.441%) | 0.0116 | 0.00936410177 (19.275%) | 0.00945507623 (18.491%) | 0.00934289216 (19.458%) | 0.0124681576 |
| pooled/cycle | 0.00238 | 0.00206541815 (13.218%) | 0.00248 | 0.00199196441 (19.679%) | 0.00201066829 (18.925%) | 0.00199604106 (19.514%) | 0.00269666956 |

## Docker execution

| Run | Reward | Pass | Fail | Failed regimes | Seconds | Peak MiB |
|---|---|---|---|---|---|---|
| dev1 | 1.0 | 174 | 0 | 0 | 31.922 | 732.7 |
| dev2 | 1.0 | 174 | 0 | 0 | 30.927 | 733.0 |
| fresh1 | 1.0 | 174 | 0 | 0 | 33.417 | 734.99 |
| fresh2 | 1.0 | 174 | 0 | 0 | 30.772 | 735.52 |
| holdout1 | 1.0 | 174 | 0 | 0 | 32.151 | 734.39 |
| holdout2 | 1.0 | 174 | 0 | 0 | 33.068 | 734.55 |
| nop | 0.0 | 1 | 1 | stopped | 3.703 | 646.93 |
| standalone_bypass | 0.0 | 1 | 1 | stopped | 4.507 | 646.38 |
| decoupled_or_static | 0.0 | 1 | 173 | 12 | 15.114 | 687.38 |
| strong_competent_baseline | 0.0 | 157 | 17 | 5 | 24.061 | 690.58 |

All paired results.json files were byte-identical. The 600 s Harbor budget gives 17.95× the slowest oracle time. The memory column uses cgroup memory.peak for the whole container. The ARM64 neuro-signal image ran offline with two CPUs, 3 GiB, no swap allowance above that cap and no GPU. The public smoke check passed.

The untouched starter and the independent predictor leave the mandatory heads unimplemented. The static estimator whitens and correlates the first vibration, then uses fixed lag and neutral shape. The strong estimator is the blind3 joint solver with covariance whitening, dual templates, a counted path, fractional fitting, reflected-packet pursuit and smoothed orientation. It failed sweep, echo, collision, weak, combined. Its failed pooled metrics were wave, cycle.

## Per-beat gates

| Run | Records passing /108 | Max R ms | Min gap ms | Min peak ratio | Max peak ratio |
|---|---|---|---|---|---|
| dev1 | 108 | 4.0074284327749865 | 524.2184459138662 | 0.9636914842327334 | 1.048721267234016 |
| fresh1 | 108 | 3.3225514016203306 | 523.8827555353913 | 0.9635231371156167 | 1.0421197653619925 |
| holdout1 | 108 | 3.343686145180982 | 524.0215695284178 | 0.9589388592357444 | 1.038389014169196 |
| decoupled_or_static | 0 | 2588.7231492827095 | 515.0 | 0.7728518003046253 | 1.345796354233863 |
| strong_competent_baseline | 102 | 21.782048789236796 | 523.9801506422327 | 0.8364676066894665 | 1.3104620892173535 |

The largest worst-regime margins outside the preferred range were dev RR at 27.208% and holdout ECG at 26.894%. Shared limits cover seed variation. The smallest margins across suites on those same regime gates were 18.464% and 18.839%. All pooled margins were between 18.32% and 20.32%.

The strong control exceeded both the individual timing and peak-ratio limits in sweep, echo, collision and weak coupling. In combined disturbances only the peak ratio failed.

## All continuous scores and margins

| Axis | Limit | Dev | Fresh | Holdout | Strong |
|---|---|---|---|---|---|
| steady/R | 0.98 | 0.635071984 (35.197%) | 0.628115655 (35.907%) | 0.654140015 (33.251%) | 0.759404274 (22.510%) |
| steady/RR | 1.37 | 0.889906311 (35.043%) | 0.882509854 (35.583%) | 0.932589744 (31.928%) | 1.03865165 (24.186%) |
| steady/T | 1.18 | 0.741867833 (37.130%) | 0.753341149 (36.158%) | 0.754234178 (36.082%) | 0.882709487 (25.194%) |
| steady/wave | 0.0164 | 0.00868283319 (47.056%) | 0.00869111875 (47.005%) | 0.00915730963 (44.163%) | 0.010495382 (36.004%) |
| steady/cycle | 0.00296 | 0.00193588919 (34.598%) | 0.0018729838 (36.724%) | 0.0020016734 (32.376%) | 0.00229299647 (22.534%) |
| accelerating/R | 0.98 | 0.631657342 (35.545%) | 0.651328023 (33.538%) | 0.692656588 (29.321%) | 0.683949602 (30.209%) |
| accelerating/RR | 1.37 | 0.893930083 (34.750%) | 0.833591828 (39.154%) | 1.0084698 (26.389%) | 0.974466681 (28.871%) |
| accelerating/T | 1.18 | 0.853728777 (27.650%) | 0.776241315 (34.217%) | 0.887312532 (24.804%) | 0.954136102 (19.141%) |
| accelerating/wave | 0.0164 | 0.00872967972 (46.770%) | 0.00858560885 (47.649%) | 0.00935172848 (42.977%) | 0.00986591642 (39.842%) |
| accelerating/cycle | 0.00296 | 0.0019494034 (34.142%) | 0.00187054038 (36.806%) | 0.00207725476 (29.822%) | 0.00219993491 (25.678%) |
| alternating/R | 0.98 | 0.588205333 (39.979%) | 0.672642468 (31.363%) | 0.630066967 (35.707%) | 0.664380891 (32.206%) |
| alternating/RR | 1.37 | 0.812481765 (40.695%) | 0.855865174 (37.528%) | 0.839611805 (38.714%) | 0.854131656 (37.655%) |
| alternating/T | 1.18 | 0.670727983 (43.159%) | 0.86605308 (26.606%) | 0.827487532 (29.874%) | 0.756505918 (35.889%) |
| alternating/wave | 0.0164 | 0.00819821374 (50.011%) | 0.00901153207 (45.052%) | 0.00861259056 (47.484%) | 0.00930693732 (43.250%) |
| alternating/cycle | 0.00296 | 0.00178052018 (39.847%) | 0.00196606282 (33.579%) | 0.00185955034 (37.177%) | 0.0020335261 (31.300%) |
| brady/R | 0.98 | 0.609769038 (37.779%) | 0.628746452 (35.842%) | 0.633820069 (35.324%) | 0.676819112 (30.937%) |
| brady/RR | 1.37 | 0.867652171 (36.668%) | 0.892652187 (34.843%) | 0.88894447 (35.114%) | 0.904769088 (33.958%) |
| brady/T | 1.18 | 0.765931334 (35.091%) | 0.772846982 (34.504%) | 0.8033587 (31.919%) | 0.894888489 (24.162%) |
| brady/wave | 0.0164 | 0.00649538896 (60.394%) | 0.00667789695 (59.281%) | 0.00694254664 (57.667%) | 0.00733747878 (55.259%) |
| brady/cycle | 0.00296 | 0.00181884131 (38.553%) | 0.00189627064 (35.937%) | 0.00196738218 (33.534%) | 0.00207659154 (29.845%) |
| tachy/R | 0.98 | 0.678834846 (30.731%) | 0.644973399 (34.186%) | 0.595504325 (39.234%) | 0.747313632 (23.744%) |
| tachy/RR | 1.37 | 0.954689207 (30.315%) | 0.854253393 (37.646%) | 0.799000424 (41.679%) | 0.98578495 (28.045%) |
| tachy/T | 1.18 | 0.770824204 (34.676%) | 0.71460032 (39.441%) | 0.662404975 (43.864%) | 0.855014108 (27.541%) |
| tachy/wave | 0.0164 | 0.0133104215 (18.839%) | 0.0125119732 (23.707%) | 0.0119894089 (26.894%) | 0.0144811401 (11.700%) |
| tachy/cycle | 0.00296 | 0.00203599773 (31.216%) | 0.00191659666 (35.250%) | 0.00183217955 (38.102%) | 0.00226134039 (23.603%) |
| sweep/R | 0.98 | 0.629302982 (35.785%) | 0.699422615 (28.630%) | 0.613429664 (37.405%) | 0.914277993 (6.706%) |
| sweep/RR | 1.37 | 0.858473619 (37.338%) | 1.00762137 (26.451%) | 0.827834117 (39.574%) | 1.17515607 (14.222%) |
| sweep/T | 1.18 | 0.839717739 (28.837%) | 0.823697061 (30.195%) | 0.748168575 (36.596%) | 1.22762015 (-4.036%) |
| sweep/wave | 0.0164 | 0.0087502457 (46.645%) | 0.00986054257 (39.875%) | 0.008721285 (46.821%) | 0.0159922941 (2.486%) |
| sweep/cycle | 0.00296 | 0.00189506905 (35.977%) | 0.00208701474 (29.493%) | 0.00189644886 (35.931%) | 0.00362923644 (-22.609%) |
| motion/R | 0.98 | 0.699316613 (28.641%) | 0.676296102 (30.990%) | 0.641702804 (34.520%) | 0.816980354 (16.635%) |
| motion/RR | 1.37 | 0.973923069 (28.911%) | 0.865520805 (36.823%) | 0.958029157 (30.071%) | 1.08060018 (21.124%) |
| motion/T | 1.18 | 0.906593895 (23.170%) | 0.8053493 (31.750%) | 0.829619785 (29.693%) | 0.995457296 (15.639%) |
| motion/wave | 0.0164 | 0.00950616141 (42.036%) | 0.00919955703 (43.905%) | 0.00900639298 (45.083%) | 0.0115390769 (29.640%) |
| motion/cycle | 0.00296 | 0.00205829473 (30.463%) | 0.00194721953 (34.216%) | 0.00199871657 (32.476%) | 0.00253903596 (14.222%) |
| bursts/R | 0.98 | 0.666536546 (31.986%) | 0.711015342 (27.447%) | 0.664237537 (32.221%) | 0.821044457 (16.220%) |
| bursts/RR | 1.37 | 0.962810878 (29.722%) | 0.948424451 (30.772%) | 0.948414934 (30.773%) | 1.12862223 (17.619%) |
| bursts/T | 1.18 | 0.821032323 (30.421%) | 0.852918237 (27.719%) | 0.768680434 (34.858%) | 1.03248272 (12.501%) |
| bursts/wave | 0.0164 | 0.0092712047 (43.468%) | 0.00957178318 (41.635%) | 0.00933728341 (43.065%) | 0.0123188146 (24.885%) |
| bursts/cycle | 0.00296 | 0.00202225758 (31.680%) | 0.00205534818 (30.563%) | 0.00198641344 (32.891%) | 0.0026478112 (10.547%) |
| echo/R | 0.98 | 0.716909487 (26.846%) | 0.711380608 (27.410%) | 0.663562752 (32.290%) | 1.01677988 (-3.753%) |
| echo/RR | 1.37 | 0.997244229 (27.208%) | 1.00551995 (26.604%) | 0.961445192 (29.822%) | 1.38400615 (-1.022%) |
| echo/T | 1.18 | 0.844932007 (28.396%) | 0.89518181 (24.137%) | 0.792456952 (32.843%) | 1.11614947 (5.411%) |
| echo/wave | 0.0164 | 0.00986407955 (39.853%) | 0.00981404129 (40.158%) | 0.00924447804 (43.631%) | 0.0164172176 (-0.105%) |
| echo/cycle | 0.00296 | 0.00209206852 (29.322%) | 0.00214859576 (27.412%) | 0.00195314433 (34.015%) | 0.00349547945 (-18.091%) |
| collision/R | 0.98 | 0.68347659 (30.257%) | 0.662208975 (32.428%) | 0.672632521 (31.364%) | 0.987458957 (-0.761%) |
| collision/RR | 1.37 | 0.950252576 (30.638%) | 0.978836608 (28.552%) | 0.917347639 (33.040%) | 1.35085484 (1.397%) |
| collision/T | 1.18 | 0.862927349 (26.871%) | 0.777071343 (34.146%) | 0.861627198 (26.981%) | 1.19286752 (-1.090%) |
| collision/wave | 0.0164 | 0.00980634299 (40.205%) | 0.00939215525 (42.731%) | 0.00930468033 (43.264%) | 0.0153041361 (6.682%) |
| collision/cycle | 0.00296 | 0.00210724621 (28.809%) | 0.00204770259 (30.821%) | 0.0019229125 (35.037%) | 0.00341331755 (-15.315%) |
| weak/R | 0.98 | 0.747387456 (23.736%) | 0.800650955 (18.301%) | 0.798071685 (18.564%) | 0.911916637 (6.947%) |
| weak/RR | 1.37 | 0.987861475 (27.893%) | 1.11704749 (18.464%) | 1.09991392 (19.714%) | 1.11880033 (18.336%) |
| weak/T | 1.18 | 0.909480233 (22.925%) | 0.964578754 (18.256%) | 0.904238433 (23.370%) | 1.10702949 (6.184%) |
| weak/wave | 0.0164 | 0.0107436522 (34.490%) | 0.0113579685 (30.744%) | 0.0107877013 (34.221%) | 0.0136580687 (16.719%) |
| weak/cycle | 0.00296 | 0.00228172937 (22.915%) | 0.0024212863 (18.200%) | 0.0024194912 (18.260%) | 0.00289546655 (2.180%) |
| combined/R | 0.98 | 0.649904316 (33.683%) | 0.647786151 (33.899%) | 0.681693033 (30.439%) | 0.90371357 (7.784%) |
| combined/RR | 1.37 | 0.908622689 (33.677%) | 0.895521329 (34.633%) | 0.965651088 (29.515%) | 1.23795813 (9.638%) |
| combined/T | 1.18 | 0.749132309 (36.514%) | 0.751292316 (36.331%) | 0.830607177 (29.610%) | 1.07770472 (8.669%) |
| combined/wave | 0.0164 | 0.00901099766 (45.055%) | 0.00878673706 (46.422%) | 0.00965930063 (41.102%) | 0.0129014286 (21.333%) |
| combined/cycle | 0.00296 | 0.00192625559 (34.924%) | 0.00189839804 (35.865%) | 0.00203732559 (31.171%) | 0.00287529821 (2.862%) |
| pooled/R | 0.83 | 0.661364378 (20.318%) | 0.677880562 (18.328%) | 0.661793163 (20.266%) | 0.825336613 (0.562%) |
| pooled/RR | 1.15 | 0.921487339 (19.871%) | 0.928113704 (19.294%) | 0.928937691 (19.223%) | 1.10281683 (4.103%) |
| pooled/T | 1.01 | 0.811407999 (19.663%) | 0.812764306 (19.528%) | 0.805849706 (20.213%) | 1.00771379 (0.226%) |
| pooled/wave | 0.0116 | 0.00936410177 (19.275%) | 0.00945507623 (18.491%) | 0.00934289216 (19.458%) | 0.0124681576 (-7.484%) |
| pooled/cycle | 0.00248 | 0.00199196441 (19.679%) | 0.00201066829 (18.925%) | 0.00199604106 (19.514%) | 0.00269666956 (-8.737%) |

From this private directory run `bash repair3/verify.sh` followed by `python3 repair3/report.py` and `python3 audit.py`. Remove the temporary image with `docker rmi -f bmebench-a-bme-123-ieeetmc-radarode-an-ode-embedded-d:dev`. The original grade.py is archived as repair3/frozen_grade.py. The final verifier changes only batching and acceptance limits relative to that file.
