# Role B verification, Round 1

**Return to Role A.** The independent reaction-only estimator passed 115/115 twice. Both runs scored 1.0 and agreed on every numerical score. All six duration families and all six pooled metrics passed. This violates the strong-control requirement even though the archived Round 0 winner fails.

## Native Harbor 0.28.0 on arm64

| Agent | Trial | Reward file | Exceptions | Harbor verifier seconds | Grader seconds |
|---|---|---:|---:|---:|---:|
| oracle | bme-124-iros-cressim-mpm-a-mater__o7QLvSa | 1.0 | 0 | 28.054429 | 27.004688 |
| nop | bme-124-iros-cressim-mpm-a-mater__7EcUMy6 | 0.0 | 0 | 2.660155 | 2.113243 |

The 600 s timeout exceeds four times 28.054429 s (112.217716 s). Both jobs used the shared Docker environment. Raw trials are in the task's oracle and nop directories under `synth/b-verify-jobs`. The launcher issued a model-cost lookup warning outside the container. The verifier requires no network.

## Independent verifier

The public handoff hashes matched. The public text and source scan found no paper identifiers, attribution, host, user, internal path or mirror leaks. The CPU image inherits root from `bmebench-base-physics-robotics:arm64`. The supplied C++ engine uses quadratic 3-D MLS-MPM scatter/gather, particle memory, arc and strand projections and rigid reactions. No GPU path is required. I found no conflicting scoring or tie rules.

I retained the fixed acquisition inputs, schedules and specimen vectors to respect the twelve-record contract. I replaced the prior grading code and regenerated all 24 replay references before opening the solution. The independent solver in `b-controls/r1/model` eliminates each nodal velocity, solves the twelve rigid velocity components and tests the eight spring and release states using a two-dimensional compliance matrix. The largest absolute changes from the supplied midpoint and target arrays were 0 and 0.00002098 respectively. The frozen manifest is `b-controls/r1/frozen.sha256`. The inputs and rebuild audit are preserved privately.

The verifier checks fixed digests, regular edits and sizes, builds from fresh sources, substitutes a double-precision impulse observer and checks host replay step counts. Each static invocation runs unprivileged in a fresh process with only the executable in its root. Limits cover address space, files, time and both output streams. The parser rejects malformed lengths, nonfinite values, invalid schedules and parameter ranges. Invalid serialized inputs are outside the public driver contract. The host checks particle position and determinants. The observer reconstructs both tool twists, nodal velocity, drag, spring residuals, irreversible release and energy changes even during fits. A failed prerequisite counts as a failed dependent case.

One build, twelve midpoint comparisons, twelve fits, twelve scored replays, 72 individual scores and six pooled scores give 115 mandatory checks. Each duration has equal weight with 18 checks and two distinct specimens. The joint gate requires every check. Replay filtering carries state through schedule wraps. The deformation comparison removes the identity tensor before computing the reference norm.

| Replay length | Layer axis | h | dt | tau | Calibration lengths | Payout increments in target traces | Frames with exactly one taut limb |
|---:|---|---:|---:|---:|---|---:|---:|
| 36 | X | 1.38 | 0.046 | 0.24 | 48, 52 | 25 | 15 |
| 44 | Y | 1.42 | 0.05 | 0.38 | 48, 52 | 27 | 11 |
| 53 | Z | 1.46 | 0.054 | 0.55 | 48, 56 | 30 | 30 |
| 62 | X | 1.5 | 0.058 | 0.73 | 48, 56 | 56 | 18 |
| 71 | Y | 1.54 | 0.062 | 0.92 | 52, 56 | 65 | 48 |
| 80 | Z | 1.58 | 0.066 | 1.12 | 52, 56 | 78 | 57 |

The sweeps vary tissue orientation, relaxation, inertia, contact geometry and preload. The recordings include clock offsets, changing filter runs, complementary exposure faults under load, disjoint dropout, drift, sparse marker visibility and background lock. Longer replays wrap the learned schedules.

## Control matrix

All controls used the frozen verifier, two CPUs, no network and a 3 GiB Docker memory ceiling. Peak memory includes compilation. Family failures count the six replay durations separately from the pooled gate.

| Control | Pass | Fail | Failed durations | Pooled failures | Reward | Grader s | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 13 | 102 | 6 | 6 | 0.0 | 3.322 | 119005184 |
| standalone | 1 | 114 | 6 | 6 | 0.0 | 2.805 | 119103488 |
| static | 37 | 78 | 6 | 6 | 0.0 | 8.220 | 668483584 |
| winner | 1 | 114 | 6 | 6 | 0.0 | 7.268 | 515911680 |
| adapted | 37 | 78 | 6 | 6 | 0.0 | 51.849 | 668508160 |
| strong-first | 115 | 0 | 0 | 0 | 1.0 | 23.344 | 668721152 |
| strong | 115 | 0 | 0 | 0 | 1.0 | 39.855 | 668655616 |

The starter violates nodal balance. The standalone constructor exits with unloaded output, failing trace accuracy and fit shape. Static uses the complete independent mechanics with midpoint parameters and constant schedules. Winner is the archived Round 0 submission checked against its three file hashes. Its first replay violates the spring law. Adapted runs that winner's estimator with the new independent physics and still fails all six durations.

The strong control uses both tools, infers clock delay from edge loss, searches bandwidth runs with a 64-path beam, profiles the lag from each available tool, and fits normalized parameters, affine drift and lag increments with twelve annealed block-Cauchy Gauss–Newton updates. It reads no marker measurements, fixture metadata or target values. The independent physics passes every midpoint. The strategy uses deterministic classical inference and the supplied simulator.

## Quantitative comparison

Each duration row takes the larger error of its two specimens independently for each method. The pooled row uses all twelve. Margin is 100 times one minus error divided by ceiling. Values below are round-trip decimal representations. Per-specimen values remain in the corresponding results files.

| Frames | Axis | Oracle | Strong | Ceiling | Oracle margin | Strong margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | tissue | 0.014126929249974683 | 0.014125292401703947 | 0.0173 | 18.3414% | 18.3509% |
| pooled | interface | 0.003538962074657405 | 0.0035391753294661214 | 0.00433 | 18.2688% | 18.2638% |
| pooled | linear | 0.0009188534075545906 | 0.000918831191056751 | 0.00113 | 18.6855% | 18.6875% |
| pooled | moment | 0.0010010391178692974 | 0.001001007641718079 | 0.00123 | 18.6147% | 18.6173% |
| pooled | marker | 0.004486266446641672 | 0.0044847069106941926 | 0.0055 | 18.4315% | 18.4599% |
| pooled | deformation | 0.007189713997702213 | 0.0071841562116961135 | 0.0088 | 18.2987% | 18.3619% |
| 36 | tissue | 0.011031013136849526 | 0.011037901811630862 | 0.014 | 21.2070% | 21.1578% |
| 36 | interface | 0.002803618142694529 | 0.0028033228459150923 | 0.0035 | 19.8966% | 19.9051% |
| 36 | linear | 0.000548694362952552 | 0.0005482542794676206 | 0.0007 | 21.6151% | 21.6780% |
| 36 | moment | 0.000752846768117319 | 0.0007525025644197389 | 0.00095 | 20.7530% | 20.7892% |
| 36 | marker | 0.0032813335173415394 | 0.0032747090997781027 | 0.0041 | 19.9675% | 20.1290% |
| 36 | deformation | 0.0059132892592775755 | 0.005899791926547671 | 0.0074 | 20.0907% | 20.2731% |
| 44 | tissue | 0.012445655731921359 | 0.012397239200165167 | 0.0155 | 19.7054% | 20.0178% |
| 44 | interface | 0.0030905474962122396 | 0.0030924714847016294 | 0.00387 | 20.1409% | 20.0912% |
| 44 | linear | 0.0011791524232298038 | 0.0011791417933480013 | 0.00148 | 20.3275% | 20.3283% |
| 44 | moment | 0.0011232721632136692 | 0.001123225462270935 | 0.00141 | 20.3353% | 20.3386% |
| 44 | marker | 0.0033376971817748605 | 0.00331896004078783 | 0.00417 | 19.9593% | 20.4086% |
| 44 | deformation | 0.005231267393264241 | 0.005182054997027747 | 0.00655 | 20.1333% | 20.8847% |
| 53 | tissue | 0.013551051112140144 | 0.013517796123053354 | 0.017 | 20.2879% | 20.4836% |
| 53 | interface | 0.003408548383227547 | 0.003409170851252902 | 0.00427 | 20.1745% | 20.1599% |
| 53 | linear | 0.0009448178865293724 | 0.0009448823096869869 | 0.00117 | 19.2463% | 19.2408% |
| 53 | moment | 0.0010172716206665045 | 0.0010173464029419506 | 0.00126 | 19.2642% | 19.2582% |
| 53 | marker | 0.0036799177209911483 | 0.0036811455813885105 | 0.0046 | 20.0018% | 19.9751% |
| 53 | deformation | 0.005469749396195519 | 0.00547800523446659 | 0.00685 | 20.1496% | 20.0291% |
| 62 | tissue | 0.014814880722466414 | 0.014857018308708584 | 0.0186 | 20.3501% | 20.1236% |
| 62 | interface | 0.003695064949195786 | 0.0036949273878922988 | 0.00462 | 20.0202% | 20.0232% |
| 62 | linear | 0.0009222303757310634 | 0.0009221693427392785 | 0.00115 | 19.8061% | 19.8114% |
| 62 | moment | 0.0013389504751133276 | 0.001338835623027155 | 0.00166 | 19.3403% | 19.3473% |
| 62 | marker | 0.005178097655529244 | 0.0051778066729540675 | 0.00647 | 19.9676% | 19.9721% |
| 62 | deformation | 0.007416979170144003 | 0.0074318692378445165 | 0.0093 | 20.2475% | 20.0874% |
| 71 | tissue | 0.01603316444572896 | 0.016031510128567423 | 0.02 | 19.8342% | 19.8424% |
| 71 | interface | 0.003990242538923712 | 0.003990340771123027 | 0.00499 | 20.0352% | 20.0333% |
| 71 | linear | 0.0017375476732341701 | 0.001737662940169269 | 0.00218 | 20.2960% | 20.2907% |
| 71 | moment | 0.001548236312974603 | 0.001548070704747723 | 0.00194 | 20.1940% | 20.2025% |
| 71 | marker | 0.0067826398197530745 | 0.006781667257828901 | 0.0085 | 20.2042% | 20.2157% |
| 71 | deformation | 0.011896696664800827 | 0.01190958390618715 | 0.015 | 20.6887% | 20.6028% |
| 80 | tissue | 0.017410431864125882 | 0.017345007916039306 | 0.0216 | 19.3961% | 19.6990% |
| 80 | interface | 0.004292358632086963 | 0.0042934487742745655 | 0.00536 | 19.9187% | 19.8983% |
| 80 | linear | 0.00111896915789317 | 0.001118783215199941 | 0.0014 | 20.0736% | 20.0869% |
| 80 | moment | 0.0011369664157369053 | 0.0011369539885521759 | 0.00142 | 19.9319% | 19.9328% |
| 80 | marker | 0.007825128984908813 | 0.007816537682568597 | 0.00975 | 19.7423% | 19.8304% |
| 80 | deformation | 0.012504493445713845 | 0.01247581432324145 | 0.0155 | 19.3258% | 19.5109% |

Minimum oracle margin is 18.2688% on pooled interface. All midpoint component discrepancies were zero. The largest strong/oracle ratio across these 42 gates was 1.00284427. A ceiling retaining 15% oracle margin must be at least 1.17647059 times the oracle error. No adjustment of these ceilings alone can reject this control while keeping that margin.

A separate instrumented oracle run (`diagnose.sh`, `physics.log`) covered 50056 contact calls. Peak nodal residual was 1.6783417412e-06 and peak spring residual was 5.97991230422e-07. The maximum energy increase was -4.1528288066. Each limit is 0.0002. Maximum tension was 9.49283691165 against 10000. Scored replay determinants including midpoints spanned 0.9356261492 to 1.075230122 within [0.65, 1.45]. Peak container memory was 633380864 bytes.

## Reproduction and repair

From the benchmark root run

```bash
id=bme-124-iros-cressim-mpm-a-material-point
b=authoring/$id/b-controls/r1
(cd tasks/$id/tests && sha256sum -c ../../../$b/frozen.sha256)
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" nop standalone static winner adapted strong
cat "$b/strong/log/reward.txt"
docker rmi -f bmebench-b-$id:verify || true
```

The strong source is `strong/identify.cpp` with SHA-256 `712e73427f8781f406a2ee712801843d8b36343d83447bf9284064841ec0684d`. The first and repeat runs agree exactly on all scores. The counterexample needs no oracle files.

Replaying the actual calibration vector and true schedules without correcting the unobserved preload gives pooled errors [0.014174999999999995, 0.003543749999999996, 0.000918887241212779, 0.001001403212498495, 0.004486829937656232, 0.007187087618546157] in table order. These nearly reproduce both methods. The preload offsets dominate the errors. The guaranteed clean tool at every exposure makes the marker stream dispensable here. For the next round, add observable calibration information about preload or score calibration-space accuracy separately. Consider intervals in which reliable marker motion is needed to disambiguate reaction faults. Change the public acquisition rules and oracle together, then validate on new draws against this same control. Retain headroom on each axis and require failures on at least two distinct regimes before promotion.
