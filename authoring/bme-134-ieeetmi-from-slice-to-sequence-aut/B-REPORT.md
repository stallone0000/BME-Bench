# Independent verification of bme-134

**Needs Role A repair.** Native Harbor accepted the oracle and rejected the untouched starter. Three regional continuous margins fall below the required 15%. The oracle had zero misses and false positives. The problem is measurement accuracy under interference.

| Regional loss | Oracle | Strong | Ceiling | Margin | Maximum oracle value for 15% |
|---|---:|---:|---:|---:|---:|
| Streak center mm | 0.03604946490309058 | 0.04840954924795746 | 0.0408 | 11.643% | 0.03468 |
| Combined center mm | 0.03844412254613411 | 0.05689446976856193 | 0.0408 | 5.774% | 0.03468 |
| Combined displacement | 0.04817010149980833 | 0.06018326020367926 | 0.04895 | 1.593% | 0.0416075 |

Investigate residual oblique streaks in the local background fit and the weighting of noisy end sections during shared motion estimation. Combined k=4 has 0.06494531332086081 displacement over 27 transitions. The high-blur pair k=6,7 contributes about 0.053 mm center error in streak. These scans locate the problem. Acceptance pools sections and transitions as specified. At unchanged performance, regional limits of 0.04523 mm and 0.05668 displacement would provide 15% on this draw. Prefer improving the estimator and revalidating on an independent draw. No limits changed here.

## Scope and freeze

All nine public hashes matched the handoff. No identifying provenance, personal paths, hosts or mirrors surfaced. Apache license references and corporate notices remain. The authorized arm64 imaging base inherits root. The public CPU requirement and zero GPU allocation govern this task. The upstream decoder source confirms the gathered proposals, prepended live queries and asymmetric attention mask. The protected single-direction driver propagates the accepted query tensors and assigns IDs. Encoder proposals are simulated. This is an adapted inference path with physical CT measurements.

I set aside prior tests unread in preblind.FFAdH7. I wrote all four verifier files before opening the solution directory. The initial generator could place a pair of long successive tracks beyond plane 17. I bounded their starting plane by the available space and froze the corrected files in B-freeze.sha256. The discarded initial oracle trial stopped during fixture generation. The results below use the corrected generator. Previous job directories were moved aside for fresh runs.

## Workloads and integrity

Twelve regimes exercise obliquity, thick slabs, endpoints, lateral contact, sequential births, displacement steps, duplicate proposals, interior dropout, detector bands, oblique streaks, small nodes and combined interference. Endpoints are also exercised in other regimes. Each uses two draws per acquisition band with six ellipsoids and two moving tubes. Independent Gaussian CDF rendering uses projected half-extents, half-pixel samples, maximum enhancement and native coordinates. There are 96 scans, 1,728 slices, 576 truth identities and 104 equally mandatory checks. The contract has binary vetoes. Observation counts determine pooling weights.

The isolated Python worker loads source directly, hashes protected bytes, checks callback calls and input integrity, and executes the fixed driver with single-threaded CPU inference. Only input arrays are staged for the worker. The parent keeps truth, checks output geometry and consecutive support, rejects overlapping duplicates, greedily matches volume envelopes with ID tie breaks and computes section and transition losses separately. Empty means fail. The worker has a 480 s timeout and a 3 GiB peak RSS check. Manual runs also used a 3 GiB container limit. Native Harbor uses the public container limit. This is ordinary bypass detection, with no hostile-root sandbox. The independent audit passed 96 perfect self-scores and rejected 576 malformed outputs. The verifier budget of 600 s is 14.29 times the measured oracle duration.

## Controls and reproduction

The bypass replaces the fixed driver with direct proposal conversion and fails the prefix gate before scoring. Static follows a single high-confidence proposal. Preferred is byte-identical to the archived winning code. It fits blurred ellipses with robust least squares, removes additive bands, favors fresh proposals, uses Hungarian matching and smooths the taper. Strong adds a classical least-squares shared translation estimate after eliminating each trajectory's intercept and slope. It fails successive births, streaks and combined interference. Six misses occur in the successive family. All five negative runs earn zero including the archived replay.

From the repository root run the commands below. The diagnostic uses the same worker restricted to the 16 affected scans. Its weighted means reproduce both regional results to floating-point precision. Each volume uses NumPy default_rng with [902735, regime, k], where streak is 9 and combined is 11. Native trial records are under synth/b-verify-jobs with the task ID and agent suffix. Copies of the final verifier outputs are in b-controls/balanced.

```bash
id=bme-134-ieeetmi-from-slice-to-sequence-aut
b=authoring/$id/b-controls/balanced
sha256sum -c authoring/$id/B-freeze.sha256
bash "$b/run.sh"
bash "$b/diagnose.sh"
docker rmi -f "bmebench-b-$id:verify" || true
python3 "$b/summarize.py"
```

## Diagnostic oracle replay

| Regime | k | Center mm | Displacement | Sections | Steps |
|---|---:|---:|---:|---:|---:|
| streak | 0 | 0.016847766944915504 | 0.029384231194233126 | 40 | 34 |
| streak | 1 | 0.019229680489540213 | 0.032889710620653934 | 35 | 29 |
| streak | 2 | 0.041917880877024645 | 0.04103608929182973 | 43 | 37 |
| streak | 3 | 0.03116277642587978 | 0.0456750132354955 | 45 | 39 |
| streak | 4 | 0.034861171679586536 | 0.03728516318912527 | 38 | 32 |
| streak | 5 | 0.03893401855610195 | 0.0394191208215673 | 39 | 33 |
| streak | 6 | 0.05305308338206764 | 0.05015130740693353 | 36 | 30 |
| streak | 7 | 0.05301911627622541 | 0.05000566324672448 | 38 | 32 |
| combined | 0 | 0.019933860980759242 | 0.03913187881402341 | 40 | 34 |
| combined | 1 | 0.022812260410313853 | 0.032926520081838447 | 32 | 26 |
| combined | 2 | 0.03165453344887677 | 0.04115534421737002 | 36 | 30 |
| combined | 3 | 0.03721984520485469 | 0.05012089655683892 | 34 | 28 |
| combined | 4 | 0.05045242515702159 | 0.06494531332086081 | 33 | 27 |
| combined | 5 | 0.05327205928698483 | 0.0542786574192396 | 35 | 29 |
| combined | 6 | 0.04514326344308871 | 0.05715537009321743 | 33 | 27 |
| combined | 7 | 0.04820305420557019 | 0.047781044211756156 | 40 | 34 |

## Native runs and controls

| Native Harbor 0.28.0 | Reward | Verification s | Inference s | Worker peak KiB | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 41.998114 | 35.39301350200549 | 569184 | 0 |
| nop | 0.0 | 14.877437 | 9.341439265292138 | 524116 | 0 |

| Candidate | Reward | Pass | Fail | Failing regimes excluding pool |
|---|---:|---:|---:|---:|
| oracle | 1.0 | 104 | 0 | 0 |
| nop | 0.0 | 13 | 91 | 12 |
| bypass | 0.0 | 0 | 1 | blocked |
| static | 0.0 | 3 | 101 | 12 |
| preferred | 0.0 | 77 | 27 | 12 |
| strong | 0.0 | 94 | 10 | 3 |

## Complete loss comparison

Margins equal 100 × (1 − oracle / ceiling). Counts have integer outcomes. Each regional count limit is 2.4 and each pooled count limit is 28.8. Negative margins indicate failures.

| Regime | Metric | Ceiling | Oracle | Margin % | Strong | Preferred |
|---|---|---:|---:|---:|---:|---:|
| pooled | missed_area | 0.014 | 0.00938048652744863 | 32.997 | 0.023975376748367333 | 0.025057874096726083 |
| pooled | excess_area | 0.0081 | 0.005485393779388816 | 32.279 | 0.005508275874015391 | 0.00661087061477554 |
| pooled | center | 0.032 | 0.025796781114569258 | 19.385 | 0.033103345629696204 | 0.04190720552491783 |
| pooled | diameter | 0.054 | 0.039544584257125835 | 26.769 | 0.04472272751751276 | 0.04472272751751278 |
| pooled | boundary | 0.0345 | 0.025434183099932502 | 26.278 | 0.025710387148347648 | 0.036005079321387246 |
| pooled | displacement | 0.041 | 0.03296505245001304 | 19.597 | 0.03328265460381348 | 0.06473983895642298 |
| pooled | misses | 28.8 | 0 | 100.0 | 6 | 6 |
| pooled | false_positives | 28.8 | 0 | 100.0 | 0 | 0 |
| oblique | missed_area | 0.0158 | 0.00916338782512705 | 42.004 | 0.0108045830555385 | 0.012013396517982897 |
| oblique | excess_area | 0.01 | 0.005068317176403774 | 49.317 | 0.0049241215038983875 | 0.00613885489710518 |
| oblique | center | 0.0408 | 0.024267141456251827 | 40.522 | 0.027159648811962166 | 0.03659525739447334 |
| oblique | diameter | 0.0578 | 0.03813753438442171 | 34.018 | 0.0420714573973959 | 0.04207145739739585 |
| oblique | boundary | 0.038 | 0.024710162205319023 | 34.973 | 0.02403746026663922 | 0.03589374264560887 |
| oblique | displacement | 0.04895 | 0.02958555421287084 | 39.56 | 0.027129794724013556 | 0.06280191036391516 |
| oblique | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| oblique | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| thick | missed_area | 0.0158 | 0.008280199959933808 | 47.594 | 0.010016945768522962 | 0.011043463319931512 |
| thick | excess_area | 0.01 | 0.005610420480885902 | 43.896 | 0.005333917233737152 | 0.006360991656661751 |
| thick | center | 0.0408 | 0.02304901631255363 | 43.507 | 0.028579364160285458 | 0.036470225976838834 |
| thick | diameter | 0.0578 | 0.038674187699868474 | 33.09 | 0.04144271347210166 | 0.04144271347210174 |
| thick | boundary | 0.038 | 0.02549781402304853 | 32.9 | 0.02394483241796293 | 0.033185857002857706 |
| thick | displacement | 0.04895 | 0.03349030546075265 | 31.583 | 0.028622581394173997 | 0.058292684497674455 |
| thick | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| thick | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| endpoints | missed_area | 0.0158 | 0.009507814227270624 | 39.824 | 0.01147030331232014 | 0.012434906510258779 |
| endpoints | excess_area | 0.01 | 0.005067072101084248 | 49.329 | 0.0048693810797426915 | 0.00583828226852434 |
| endpoints | center | 0.0408 | 0.02495257910573439 | 38.842 | 0.02990007933152962 | 0.03799609843366751 |
| endpoints | diameter | 0.0578 | 0.04037513758597533 | 30.147 | 0.04337138934343951 | 0.04337138934343955 |
| endpoints | boundary | 0.038 | 0.0244149552643672 | 35.75 | 0.023298316286543195 | 0.03355150409788587 |
| endpoints | displacement | 0.04895 | 0.03051754554072406 | 37.656 | 0.029129687584457088 | 0.05914363470529404 |
| endpoints | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| endpoints | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| lateral | missed_area | 0.0158 | 0.009102302048056858 | 42.39 | 0.013983794465731548 | 0.014850165643848954 |
| lateral | excess_area | 0.01 | 0.005312363171462279 | 46.876 | 0.0046525311512522274 | 0.00552800132444949 |
| lateral | center | 0.0408 | 0.024242716934204572 | 40.582 | 0.034694879975779615 | 0.04293503044925717 |
| lateral | diameter | 0.0578 | 0.03926477077388246 | 32.068 | 0.05232558857862319 | 0.05232558857862313 |
| lateral | boundary | 0.038 | 0.024641261258146686 | 35.155 | 0.024736967060164237 | 0.0358784380559735 |
| lateral | displacement | 0.04895 | 0.03264680418899049 | 33.306 | 0.030846026490140118 | 0.06585760464761409 |
| lateral | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| lateral | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| successive | missed_area | 0.0158 | 0.009688171361891172 | 38.682 | 0.15317001414511366 | 0.15261621203214776 |
| successive | excess_area | 0.01 | 0.005288463512781459 | 47.115 | 0.00670524040682366 | 0.0060606671505572165 |
| successive | center | 0.0408 | 0.02515376028418536 | 38.349 | 0.04003809573929046 | 0.036959491409752604 |
| successive | diameter | 0.0578 | 0.03962566819201212 | 31.443 | 0.04326900128527117 | 0.043269001285271336 |
| successive | boundary | 0.038 | 0.023189000451663878 | 38.976 | 0.027671382811328832 | 0.030985643745829957 |
| successive | displacement | 0.04895 | 0.0274844399924295 | 43.852 | 0.04003570257387111 | 0.05272538648518037 |
| successive | misses | 2.4 | 0 | 100.0 | 6 | 6 |
| successive | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| steps | missed_area | 0.0158 | 0.008909514916917972 | 43.611 | 0.01081471406233294 | 0.01188213551432641 |
| steps | excess_area | 0.01 | 0.004533755552916457 | 54.662 | 0.004628833696733972 | 0.005700968314981527 |
| steps | center | 0.0408 | 0.0213227319016952 | 47.738 | 0.026386471490227215 | 0.03559687486528247 |
| steps | diameter | 0.0578 | 0.0377039057880103 | 34.768 | 0.04179931950438948 | 0.04179931950438962 |
| steps | boundary | 0.038 | 0.023392335769555354 | 38.441 | 0.02291321993309031 | 0.033487119554802276 |
| steps | displacement | 0.04895 | 0.02763988445941959 | 43.534 | 0.024388397471857427 | 0.06068214799728894 |
| steps | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| steps | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| duplicates | missed_area | 0.0158 | 0.00947548583929675 | 40.029 | 0.01124352118188129 | 0.012163107583982645 |
| duplicates | excess_area | 0.01 | 0.004702509725529153 | 52.975 | 0.0046328473794397034 | 0.005557874139853883 |
| duplicates | center | 0.0408 | 0.023135036642969214 | 43.296 | 0.027675244986264853 | 0.03478707480284668 |
| duplicates | diameter | 0.0578 | 0.03893366219750394 | 32.641 | 0.04253218977777583 | 0.04253218977777567 |
| duplicates | boundary | 0.038 | 0.024679804249686316 | 35.053 | 0.02332116713436101 | 0.03179837924162315 |
| duplicates | displacement | 0.04895 | 0.03209242393912653 | 34.438 | 0.027541981086524323 | 0.05442736619659442 |
| duplicates | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| duplicates | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| dropout | missed_area | 0.0158 | 0.007852927536977191 | 50.298 | 0.01010804374258193 | 0.01143166307618044 |
| dropout | excess_area | 0.01 | 0.0057579067367947235 | 42.421 | 0.005548666419771239 | 0.0068741125748729495 |
| dropout | center | 0.0408 | 0.024325308217274116 | 40.379 | 0.029310386426543118 | 0.03977091256229439 |
| dropout | diameter | 0.0578 | 0.036078729098942414 | 37.58 | 0.04008476697470744 | 0.040084766974707434 |
| dropout | boundary | 0.038 | 0.024517248221165727 | 35.481 | 0.02382823863587277 | 0.036025089916385644 |
| dropout | displacement | 0.04895 | 0.0295957100074541 | 39.539 | 0.02840309523431042 | 0.06377450086736991 |
| dropout | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| dropout | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| bands | missed_area | 0.0158 | 0.008635719347150891 | 45.344 | 0.010238085730154495 | 0.011415712109177056 |
| bands | excess_area | 0.01 | 0.005417677099682234 | 45.823 | 0.004932720970084226 | 0.006117147060501419 |
| bands | center | 0.0408 | 0.023077122358161724 | 43.438 | 0.025966465853354596 | 0.03550500640109519 |
| bands | diameter | 0.0578 | 0.04036922123938158 | 30.157 | 0.04268170467040497 | 0.042681704670405045 |
| bands | boundary | 0.038 | 0.02552640969390559 | 32.825 | 0.024391271061605765 | 0.034365192221254975 |
| bands | displacement | 0.04895 | 0.03341835019421058 | 31.73 | 0.031047903425617102 | 0.06096880026432686 |
| bands | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| bands | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| streak | missed_area | 0.0158 | 0.011072208362432641 | 29.923 | 0.013390209982253846 | 0.01588211761014897 |
| streak | excess_area | 0.01 | 0.00718902500774776 | 28.11 | 0.00833187078224991 | 0.010839304674157618 |
| streak | center | 0.0408 | 0.03604946490309058 | 11.643 | 0.04840954924795746 | 0.0657153331453618 |
| streak | diameter | 0.0578 | 0.04330375130598824 | 25.08 | 0.044705250439154104 | 0.04470525043915405 |
| streak | boundary | 0.038 | 0.029200519207458087 | 23.157 | 0.032436605907086656 | 0.04745741849842758 |
| streak | displacement | 0.04895 | 0.04079399602951817 | 16.662 | 0.05040343685875253 | 0.09106005700273961 |
| streak | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| streak | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| small | missed_area | 0.0158 | 0.008971710690547792 | 43.217 | 0.010826499948918693 | 0.01169366460948426 |
| small | excess_area | 0.01 | 0.005480899351400808 | 45.191 | 0.005034316587513645 | 0.005907247402127049 |
| small | center | 0.0408 | 0.024509827624355957 | 39.927 | 0.028340946709014676 | 0.035085730677202984 |
| small | diameter | 0.0578 | 0.037259587715172 | 35.537 | 0.04049975662451313 | 0.04049975662451311 |
| small | boundary | 0.038 | 0.025513491410833762 | 32.859 | 0.024291185445549507 | 0.03217866309190035 |
| small | displacement | 0.04895 | 0.034325086723781914 | 29.877 | 0.029459788274941806 | 0.055602657579603414 |
| small | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| small | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
| combined | missed_area | 0.0158 | 0.012586641306824508 | 20.338 | 0.019928402623452492 | 0.02172964806912813 |
| combined | excess_area | 0.01 | 0.006770918831855597 | 32.291 | 0.007117862459212817 | 0.008943111414571795 |
| combined | center | 0.0408 | 0.03844412254613411 | 5.774 | 0.05689446976856193 | 0.07100036830261378 |
| combined | diameter | 0.0578 | 0.04607850225649957 | 20.279 | 0.0650187926479095 | 0.06501879264790957 |
| combined | boundary | 0.038 | 0.03152583931336937 | 17.037 | 0.03660850786733963 | 0.049670249932501444 |
| combined | displacement | 0.04895 | 0.04817010149980833 | 1.593 | 0.06018326020367926 | 0.09725649192294944 |
| combined | misses | 2.4 | 0 | 100.0 | 0 | 0 |
| combined | false_positives | 2.4 | 0 | 100.0 | 0 | 0 |
