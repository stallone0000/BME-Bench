# Round 2 repair and verification

## Which evidence applies

The 19 checks in the earlier C audit cover a previous task. The five files saved under r2final/frozen match B’s 356-check freeze. B’s independent generator remains unchanged. Four families cross three different acquisition and tissue settings, yielding 12 separately bounded examinations. Each includes a 40-view baseline and a 32, 35 or 36-view follow-up. The paired 48 or 56 pixel sections have different boundaries and tissue levels. Enhancement can be bilateral, localized to one section, or accompanied by washout. Fluence and spectrum alternation, long and short detector persistence, missing pulses and channels, and saturating drift and offset errors are superimposed on noisy measurements with spikes. No patient data or fitted clinical performance claim is involved.

## Execution and diagnosis

Each rotation has four reconstruction updates. The parent applies the protected conditional and null transformer, guidance and interpolant conversion after each one. It probes the full-grid projection and transpose at the submitted shifts each time. The final bounded image drives both scoring and the estimated detector history. Real and estimated reservoir states evolve separately through every pulse, including missing views. No follow-up observation is available until baseline commitment. See PROVENANCE.md for the exact source mapping and the scale adaptations.

The old fidelity step already resolved most of the section difference on the first baseline. In a diagnostic replay (r2final/original.log, errors scaled by 1000), the material fit gave section error 0.000557. Extrapolating a displacement from earlier times and applying the final prior gave 0.001468. The effect matters at displaced tissue boundaries. The new worker can import its own digest-checked read-only copy of the public prior. No file or state is shared with the parent sampler. The parent still owns every scored application. Scoring formulas, operator tolerance, measurement equations, locks, resource checks and chronology are unchanged.

The solution uses a shifted normal-equation CG warm start, pulse-order mixing and its transpose, spectral derivatives and joint robust minimization over latent material, per-view drift and a common channel field. Spatial gradients and section jumps now have separate strengths. Continuation narrows the material penalty and reduces outlier influence after the initial fit. An estimated tissue support suppresses unconstrained air modes. Later stages take the actual prior outputs as fidelity targets. The final candidate is refined using local prior evaluations. When positivity prevents a correction, the solver accounts for its effect on section contrast and redistributes residual line-integral error along paths through tissue. Neither data generation nor the controller reads the solution. The solution has no phantom constants, acquisition identifiers, test paths, hidden seeds or stored outputs.

During development the old score was retained for reproduction. The first full correction cleared every old ceiling on both 603710 and 28369071. The second draw nevertheless exposed an unstable change estimate. Its persistence/1 temporal RMSE of 0.000521 fell to 0.000258 in a separate diagnostic after fitting the change in material coordinates. The corresponding pilot logs are r2/check.log and r2/sparse.log. A later development pair used 637729565 for stress testing. The final solver uses the previous prior displacement to initialize three local corrections, enforces locked drift inside the nonlinear optimization and fits sparse material changes relative to the current examination's cached baseline. The calibration, displacement and support settings are shared across examinations. The first stress replay on 675196726 passed the binary score but had only 12.66% worst temporal margin. The final change increases temporal regularization at the last follow-up stage according to the direct signal fraction in the panel model. This is a continuous function of the public memory weights. No limits were changed for this repair. The original measurement is stored under prior-trial. The blind draw was generated after this update.

The independent numerical check in r2final/physics.py compares the solution's matrix readout with scalar replay, probes adjoint duality, measures a centered directional derivative through spectrum and persistence, and verifies truth support over all 24 rotations. See physics.log for the measured maxima. The tests use no hidden truth in the worker. The baseline and follow-up estimates cannot be revised after commitment.

The third draw used a generator-only preflight after seed 860773536 failed its ordinary-sample coverage assertion in dropout/0. The verifier aborted before delivering that examination to the solver. Both rejected runs are retained as blind1 and blind2. The script preflight.sh takes the first consecutive valid base, testing coverage and sensitivity without inspecting any reconstruction. It accepted 860773537. All twelve original cases remain required, with no omitted pixels, acquisitions or scores. The only stress change is the seed base. The rejected draw is outside the public domain.

After measuring the three distributions with the fixed estimator, the final scoring pass tightened temporal mean and maximum from 0.000326 and 0.000358 to 0.000310 and 0.000347, section maximum from 0.000810 to 0.000800, and projection maximum from 0.00893 to 0.00880. The calibration maximum moved from the provisional 0.001785 to 0.001795, below B’s 0.002023. The largest calibration observation on the new draw was 0.00146944. The final ceilings were calibrated using these observations. The blind column establishes solver transfer, not a separate holdout for selecting thresholds. The measurement and decision comparison with the preceding calibration run is recorded in compare.log. None of the final thresholds is looser than the one B tested.

Three launch attempts while replacing the development image picked up the earlier contract and failed its digest check. Their logs are under stale-image. The final runs use the completed build and matching fixed.sha256. No integrity check was disabled. The task specifies two CPU cores, zero GPUs and 4096 MiB for Harbor. Direct Docker verification used a stricter 3 GiB hard limit. The GPU flag in the seed describes the reference stack. This implementation fits on CPU.

The ceiling change affected one TV control decision. Dropout/2 temporal RMSE was 0.00035403259 in both runs. It passed the provisional 0.000358 ceiling and failed the final 0.000347 ceiling. Its binary reward remained zero. Every score measurement was identical across the two scoring passes.


## Docker evidence

The seed base is 603710 for the frozen suite, 675196726 for a stress replay and 860773537 for a new draw after solver selection. The stress replay substitutes the base in a disposable copy of scans.py, retaining family, anatomy, noise, coverage and conditioning rules. All other checks are identical. Each pair matched exactly on the first 355 records, including all 192 probe errors and all 65 numerical scores. The resource record varies by run. RSS samples count shared mappings more than once and can miss short peaks. Each run also has a 3 GiB cgroup limit with swap disabled. The CPU-only image uses the authorized arm64 imaging base. No GPU slot or network is used.

| Run | Reward | Passed / 356 | Failed groups / 4 | Exams failing ≥2 axes / 12 | Failed pooled axes | Seconds | Peak sampled RSS MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| dev1 | 1.0 | 356 | 0 | 0 | none | 42.09 | 1641.2 | 1084.3 |
| dev2 | 1.0 | 356 | 0 | 0 | none | 36.24 | 1625.6 | 1081.2 |
| fresh1 | 1.0 | 356 | 0 | 0 | none | 40.44 | 1639.2 | 1083.9 |
| fresh2 | 1.0 | 356 | 0 | 0 | none | 34.10 | 1636.9 | 1069.9 |
| unseen1 | 1.0 | 356 | 0 | 0 | none | 46.41 | 1643.1 | 1088.7 |
| unseen2 | 1.0 | 356 | 0 | 0 | none | 36.63 | 1645.7 | 1090.0 |
| nop | 0.0 | 99 | 4 | 12 | attenuation, temporal, section, calibration, projection | 15.54 | 921.9 | 628.3 |
| standalone_bypass | 0.0 | 99 | 4 | 12 | attenuation, temporal, section, calibration, projection | 11.45 | 926.7 | 626.0 |
| decoupled_or_static | 0.0 | 291 | 4 | 12 | attenuation, temporal, section, calibration, projection | 14.14 | 920.0 | 625.5 |
| strong_competent_baseline | 0.0 | 291 | 4 | 12 | attenuation, temporal, section, calibration, projection | 90.45 | 982.9 | 673.0 |
| tv_feedback | 0.0 | 314 | 4 | 11 | attenuation, temporal, section, calibration | 63.90 | 1647.5 | 1078.9 |

The starter is untouched for nop. The standalone control runs a damped sparse inversion outside the editable modules and leaves the workflow unchanged. The static control uses normalized iterative reconstruction with a fixed encoder and a valid adjoint. The independent strong control is byte-identical to B’s bounded robust L-BFGS-B solver, including spectral conversion, causal convolution and its transpose, TV across the image and sections, temporal and channel sharing and prior correction. The additional TV control uses the local prior correction, nonlinear physics and an increased iteration budget with smooth TV. All control sources are under a-controls/r2.

## Numerical comparison

Headroom is 100 × (1 − measured / ceiling). Worst means the largest of all 12 examination errors, equivalently the largest family maximum. The pooled row uses the arithmetic mean. The strong column uses B’s solver on the frozen suite. Every ceiling was tightened from B’s original values.

| Error | Statistic | Limit | Dev | Margin | Replay | Margin | Blind | Margin | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| attenuation | mean | 0.001 | 0.0007981265406 | 20.187% | 0.0007816818548 | 21.832% | 0.0007922551235 | 20.774% | 0.005900835313 |
| attenuation | worst | 0.00109 | 0.0008557284214 | 21.493% | 0.0008826357736 | 19.024% | 0.000869025503 | 20.273% | 0.01044566867 |
| temporal | mean | 0.00031 | 0.0002458894444 | 20.681% | 0.0002467047489 | 20.418% | 0.0002434674018 | 21.462% | 0.001639653122 |
| temporal | worst | 0.000347 | 0.0002789666862 | 19.606% | 0.0002878613131 | 17.043% | 0.0002650203194 | 23.625% | 0.00325814672 |
| section | mean | 0.000729 | 0.00057226315 | 21.500% | 0.0005792676526 | 20.539% | 0.0005867869566 | 19.508% | 0.006462701042 |
| section | worst | 0.0008 | 0.0006161152038 | 22.986% | 0.0006188905095 | 22.639% | 0.0006521803362 | 18.477% | 0.0105334057 |
| calibration | mean | 0.00141 | 0.001091612588 | 22.581% | 0.001107192554 | 21.476% | 0.001122890103 | 20.362% | 0.01642890707 |
| calibration | worst | 0.001795 | 0.001367441579 | 23.819% | 0.00138750287 | 22.702% | 0.001469441316 | 18.137% | 0.03714742051 |
| projection | mean | 0.00814 | 0.006502681643 | 20.114% | 0.006265754026 | 23.025% | 0.006355502114 | 21.923% | 0.01512357038 |
| projection | worst | 0.0088 | 0.007056481538 | 19.813% | 0.007099881062 | 19.320% | 0.006804368926 | 22.678% | 0.02010406776 |

## Per-examination results

| Suite | Examination | Attenuation | Temporal | Section | Calibration | Projection |
|---|---|---:|---:|---:|---:|---:|
| dev1 | spectrum/0 | 0.000833995526 | 0.000278966686 | 0.000575015992 | 0.000979843713 | 0.00701658497 |
| dev1 | spectrum/1 | 0.000851367508 | 0.000262419685 | 0.000611812455 | 0.000986521084 | 0.00673487779 |
| dev1 | spectrum/2 | 0.000748517129 | 0.000224135687 | 0.000531304066 | 0.000926030119 | 0.00681124774 |
| dev1 | persistence/0 | 0.000855728421 | 0.000257216785 | 0.000597234026 | 0.00136744158 | 0.00645185967 |
| dev1 | persistence/1 | 0.000832291012 | 0.000222927918 | 0.000605763145 | 0.00122636337 | 0.00602831051 |
| dev1 | persistence/2 | 0.000680083184 | 0.00022189982 | 0.000512313539 | 0.00108731345 | 0.00545859096 |
| dev1 | dropout/0 | 0.000840671046 | 0.000273008611 | 0.000564502975 | 0.00105149852 | 0.00705648154 |
| dev1 | dropout/1 | 0.000843445746 | 0.000232443173 | 0.000594853658 | 0.00124498484 | 0.0065506645 |
| dev1 | dropout/2 | 0.000740964839 | 0.000218657521 | 0.000512382334 | 0.00102735829 | 0.00663166461 |
| dev1 | drift/0 | 0.000777355066 | 0.000269133992 | 0.000577390611 | 0.00101433918 | 0.00622030513 |
| dev1 | drift/1 | 0.000847427811 | 0.000240835281 | 0.000616115204 | 0.00118471815 | 0.00663982012 |
| dev1 | drift/2 | 0.000725671199 | 0.000249028173 | 0.000568469794 | 0.00100293875 | 0.00643177219 |
| fresh1 | spectrum/0 | 0.000790829552 | 0.000264678205 | 0.000561139062 | 0.000924158093 | 0.0064993665 |
| fresh1 | spectrum/1 | 0.000862629902 | 0.000248793409 | 0.000612680047 | 0.00102395835 | 0.00673304948 |
| fresh1 | spectrum/2 | 0.000692751647 | 0.000230937567 | 0.000513822746 | 0.000991976725 | 0.00598484533 |
| fresh1 | persistence/0 | 0.00082739922 | 0.000287861313 | 0.000594844448 | 0.00119063376 | 0.00632493841 |
| fresh1 | persistence/1 | 0.000794372618 | 0.000215257096 | 0.000618629966 | 0.0012690158 | 0.00551338012 |
| fresh1 | persistence/2 | 0.000711648467 | 0.000221890396 | 0.000568399247 | 0.00120663528 | 0.00562671951 |
| fresh1 | dropout/0 | 0.00082958784 | 0.000258999605 | 0.000590674723 | 0.00127826444 | 0.00681559912 |
| fresh1 | dropout/1 | 0.000882635774 | 0.000249524284 | 0.00061889051 | 0.00138750287 | 0.00709988106 |
| fresh1 | dropout/2 | 0.000700963581 | 0.000227524795 | 0.000568602364 | 0.0010489925 | 0.00588493269 |
| fresh1 | drift/0 | 0.000739122677 | 0.000268113378 | 0.000555290711 | 0.00100385178 | 0.00599074938 |
| fresh1 | drift/1 | 0.00082580938 | 0.000260890662 | 0.000603282275 | 0.00110729968 | 0.00634840945 |
| fresh1 | drift/2 | 0.000722431601 | 0.000225986276 | 0.000544955733 | 0.000854021372 | 0.00636717725 |
| unseen1 | spectrum/0 | 0.000803210615 | 0.00025479602 | 0.000563422097 | 0.000981446425 | 0.00662402434 |
| unseen1 | spectrum/1 | 0.000785806464 | 0.000246884831 | 0.000602927401 | 0.000956368139 | 0.00594961476 |
| unseen1 | spectrum/2 | 0.000747512871 | 0.000207072206 | 0.00058037289 | 0.000813002104 | 0.00664457306 |
| unseen1 | persistence/0 | 0.000834964472 | 0.000265020319 | 0.00063011025 | 0.00141697532 | 0.00638935033 |
| unseen1 | persistence/1 | 0.000816084879 | 0.000238157733 | 0.000652180336 | 0.00120042766 | 0.00572855404 |
| unseen1 | persistence/2 | 0.00080025269 | 0.000238598761 | 0.000581864214 | 0.00123109008 | 0.00613945152 |
| unseen1 | dropout/0 | 0.000825672685 | 0.00025379689 | 0.000582745145 | 0.00146944132 | 0.00680436893 |
| unseen1 | dropout/1 | 0.000869025503 | 0.000243908584 | 0.000622180667 | 0.00104501467 | 0.00678495283 |
| unseen1 | dropout/2 | 0.000714476156 | 0.000238945382 | 0.000559503392 | 0.000987195002 | 0.00624298089 |
| unseen1 | drift/0 | 0.000796672928 | 0.000248706028 | 0.000551066172 | 0.000996480478 | 0.00656989748 |
| unseen1 | drift/1 | 0.00084138946 | 0.000246812324 | 0.000609827098 | 0.000941684654 | 0.00651553624 |
| unseen1 | drift/2 | 0.00067199276 | 0.000238909744 | 0.000505243817 | 0.0014355554 | 0.00587272096 |
| strong_competent_baseline | spectrum/0 | 0.00490928637 | 0.00119718235 | 0.00589797027 | 0.00732892479 | 0.0149047391 |
| strong_competent_baseline | spectrum/1 | 0.00516361017 | 0.00120343434 | 0.00636397927 | 0.00986457389 | 0.0136858826 |
| strong_competent_baseline | spectrum/2 | 0.00311118265 | 0.000936160729 | 0.00351876921 | 0.00543341731 | 0.0141958212 |
| strong_competent_baseline | persistence/0 | 0.0104456687 | 0.00325814672 | 0.0101088151 | 0.0371474205 | 0.0201040678 |
| strong_competent_baseline | persistence/1 | 0.0102582072 | 0.00232867673 | 0.0105334057 | 0.0291962962 | 0.0172661821 |
| strong_competent_baseline | persistence/2 | 0.00600056354 | 0.00162868079 | 0.00737599893 | 0.0197750481 | 0.0148298898 |
| strong_competent_baseline | dropout/0 | 0.00726531415 | 0.00211674921 | 0.00766878257 | 0.0232111308 | 0.0182058614 |
| strong_competent_baseline | dropout/1 | 0.00651768182 | 0.00189139807 | 0.0072076902 | 0.0211222853 | 0.0147560679 |
| strong_competent_baseline | dropout/2 | 0.00404274333 | 0.0013196157 | 0.00444315749 | 0.015268515 | 0.0138686104 |
| strong_competent_baseline | drift/0 | 0.00452541384 | 0.00133286021 | 0.00471922975 | 0.011632265 | 0.0137957055 |
| strong_competent_baseline | drift/1 | 0.00518510312 | 0.00144115951 | 0.00591478057 | 0.00938268741 | 0.0125478122 |
| strong_competent_baseline | drift/2 | 0.00338524894 | 0.00102177311 | 0.00379983342 | 0.00778432037 | 0.0133222046 |
| tv_feedback | spectrum/0 | 0.00118461377 | 0.000426710497 | 0.00122575504 | 0.00129263806 | 0.007277144 |
| tv_feedback | spectrum/1 | 0.00121455582 | 0.000407563308 | 0.00123695998 | 0.00156341127 | 0.0070004789 |
| tv_feedback | spectrum/2 | 0.000911068462 | 0.000346382995 | 0.000856683753 | 0.00109697712 | 0.00699660706 |
| tv_feedback | persistence/0 | 0.00164698655 | 0.00050703553 | 0.00180366991 | 0.00307653803 | 0.00676620247 |
| tv_feedback | persistence/1 | 0.00171833883 | 0.000448306649 | 0.00182970954 | 0.00223232517 | 0.00626786248 |
| tv_feedback | persistence/2 | 0.00101743847 | 0.000411661898 | 0.00104983164 | 0.00237932188 | 0.00554302426 |
| tv_feedback | dropout/0 | 0.00119994515 | 0.000444701103 | 0.0011427026 | 0.00206755682 | 0.00727487286 |
| tv_feedback | dropout/1 | 0.00130707542 | 0.000417849804 | 0.00130529743 | 0.00208217176 | 0.00678708779 |
| tv_feedback | dropout/2 | 0.000942702444 | 0.000354032594 | 0.000851523634 | 0.00205773659 | 0.00679546411 |
| tv_feedback | drift/0 | 0.0010981011 | 0.000430999414 | 0.00106581071 | 0.0017634443 | 0.00652809045 |
| tv_feedback | drift/1 | 0.00124758131 | 0.000451548425 | 0.00126840957 | 0.00187861585 | 0.00684415998 |
| tv_feedback | drift/2 | 0.000883585616 | 0.000368105355 | 0.000844051093 | 0.00134715614 | 0.00652955286 |

## Discrete gates and reproducibility

All oracle runs passed integrity, 96 stage checks (finite real outputs, dimensions, image bounds, support, drift, locks, offsets, token and guidance), 96 forward and 96 transpose probes, 60 individual scores, five pooled scores, worker completion and resources. The largest probe deviation was 0 against 1e−7. There is no fractional score for discrete checks. The longest of the six verifier measurements was 46.41 s, giving 12.93× against 600 s.

In r2final, freeze.sha256 covers the final task tree. Each run directory contains run.log and verifier/results.json with the case-level evidence and verifier/reward.txt. Use bash gate.sh to build, bash pair.sh dev and bash pair.sh fresh and bash pair.sh unseen for the pairs, and bash controls.sh nop standalone_bypass decoupled_or_static strong_competent_baseline tv_feedback for controls. The paired draws test repeatability under this phantom distribution. The experiment does not establish a bound for all possible registered anatomy or hardware.

## Native Harbor 0.28.0

Job native-1798581542 in r2final/jobs completed the oracle trial with zero Harbor errors, no exception and reward 1.0. All 356 checks passed. All 355 non-resource records matched the final offline development run exactly. The verifier monitor recorded 56.43 seconds and 1642.3 MiB peak sampled RSS.
