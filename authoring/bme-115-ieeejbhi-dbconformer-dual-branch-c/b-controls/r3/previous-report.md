# Round 2 blind verification

**Needs Role A repair.** The oracle exceeds 5 of 52 fidelity limits. Another 6 pass with less than 15% headroom. All 48 confident classifications preserve sign. The weighted baseline fails 39 limits across all 12 sessions, and the archived Round 1 winner fails 48. The controls discriminate successfully.

The most direct counterexample is session index 4, seed 815731. Three 90-sample losses each affect eight contacts. The oracle gives 0.07907092237433352 erased error against 0.062 and 0.000023739687937044377 weight error against 0.0000198. Eye weight error, combined erased error and pooled weight error also exceed their limits. Additional headroom shortfalls affect bridges erased, banks field, dense erased, combined field and weights, and pooled erased.

Role A should test the bank losses with changing high-noise contacts and verify that the source prior generalizes to colored activity with narrow lateral rhythms. Check downstream weight fidelity during eye pickup even when field recovery passes. To retain the present limits, bank erased error must reach 0.0527 or below and pooled weight error must reach 0.00001445 or below for 15% headroom. If changing limits, validate against fresh subjects and both optimizers. The full table gives each required ceiling for the present oracle indirectly by dividing the oracle value by 0.85. No limit was changed in this review.

The public task omits an explicit network restriction. The observed native Docker network had Internal=false. The verifier needs no network, and the manual controls used Docker network none. For enforced isolation set the Harbor environment network policy to no network and refresh the public hash.

## Reproduction

Run from the benchmark root. The Harbor script moves prior job directories aside before launching the two trials. For a single generator counterexample use all six packets from `bench.session(4)` in order with a fresh stream. The full run is required for pooled values.

```bash
id=bme-115-ieeejbhi-dbconformer-dual-branch-c
b=authoring/$id/b-controls/r2
docker build -t bmebench-b-$id:verify tasks/$id/environment
docker run --rm --network none -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$b:/ctrl:ro" bmebench-b-$id:verify python3 /ctrl/audit.py
bash "$b/corrected/run.sh" standalone-bypass malformed static strong weighted
docker rmi -f bmebench-b-$id:verify || true
bash "$b/harbor.sh"
```

## Independence and coverage

The ten public SHA-256 values matched the handoff. I found no provenance leak. The ARM64 neuro-signal base had an empty user setting and the Dockerfile inherited root. The only public URL is the license. The CPU task integrates the supplied online covariance function with real calibrated temporal and spatial encoders, learned pooling and classification.

I moved existing tests unopened to `preexisting-tests` and froze my replacement in `blind-freeze.sha256` before inspecting the solution. My subsequent physics audit found a unit error in the two rhythm frequencies. I divided DFT indices by four to obtain hertz, discarded the affected runs and reran the controls and Harbor. Compare `b-controls/r2/initial.py` with `tests/bench.py`. The final manifest is `b-controls/r2/final.sha256`. No seed, limit or scoring rule changed.

The generator uses seed 815039 + 173 × session index from zero. The eight ordinary sessions vary bridge sparsity, spikes and contact pops, simultaneous outages, extreme delay, bank loss, lateral rebound, extreme base gain and dense bridges with transients. Eye, muscle and dual sessions increase witness coupling. Combined adds 8-sample interruptions, wider banks and frequent faults to dual pickup and dense shunting. A separate audit checks subspace, DFT support, nodal balance, delay memory, witness span, noise ranges and detector recurrence. Across 72 windows clean RMS was 3.871–4.129 µV, condition numbers were 1.648–2.092 and 19.399–23.999% of samples were missing. No malformed packets are required by the contract. The malformed control returns the wrong dtype.

Five source checks guard both edited files, both immutable files and the helper AST. Each new worker gets exactly one packet at a time. A fixed-length reply commits field, gain, aligned input, network outputs and six layer traces before the next packet. The worker checks covariance calls, types and calibrated state. The parent checks physical constraints, alignment, independent inference, telemetry, traces and confident signs. Each completed window contributes one mandatory case. Session and pooled values add 52 cases for 129 in total. All checks are mandatory and pooling weights all windows equally. Early failures report executed checks. The shell installs a failure receipt before launching the 540-second verifier. RSS sampling every 50 ms counts shared pages repeatedly and can miss short spikes. Shared root assumes compliance with the contract's prohibition on tampering.

## Controls

The standalone decoder bypasses Backbone. Static projects the witness residual onto the allowed spatiotemporal space and holds gain at unity. Strong is the byte-identical Round 1 winner from `b-controls/r1/strong`. It jointly estimates the electronics, witness pickup and latent EEG with bounded L-BFGS-B, analytic gain derivatives and three robust loss scales. Weighted extends it with four continuation stages, inverse noise variance weighting and a frequency-dependent quadratic penalty favoring mu and beta activity. Both carry delay and gain across packets and preserve the full decoder. Logs and scripts are in `b-controls/r2/corrected`. Numerical and reversal counts exclude unexecuted checks.

## Harbor 0.28.0 and control results

Native Docker shared-container jobs under `synth/b-verify-jobs` used the task ID with -oracle and -nop suffixes. Both finished with zero exceptions. Trial XZgv4Cb took 60.284861 s in verification, and JkhabxK took 2.200076 s. The 600 s timeout exceeds four times the slower verification time of 241.139444 s. The first corrected pair in the corrected subdirectory took 44.113728 and 2.446235 s, also with zero exceptions and both rewards 0.0. All 129 oracle case records were identical across runs. Peak sampled oracle RSS across both was 1,184,260,096 bytes. The matrix uses the requested job directory. Run `python3 "$b/summary.py"` to regenerate the tables.

| Run | Reward | Passed | Failed | Total | Failed numerical limits | Confident reversals or ties | Peak RSS bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 124 | 5 | 129 | 5 | 0 | 1179275264 |
| nop | 0.0 | 3 | 2 | 5 | 0 | 0 | 514535424 |
| standalone-bypass | 0.0 | 5 | 1 | 6 | 0 | 0 | 1081389056 |
| malformed | 0.0 | 5 | 1 | 6 | 0 | 0 | 1057423360 |
| static | 0.0 | 76 | 53 | 129 | 52 | 1 | 1114484736 |
| strong | 0.0 | 81 | 48 | 129 | 48 | 0 | 1165623296 |
| weighted | 0.0 | 90 | 39 | 129 | 39 | 0 | 1160290304 |

## Numerical comparisons

Headroom is 100 × (1 − oracle / ceiling). Values use unrounded scores.

| Session | Axis | Oracle | Weighted | Round 1 | Ceiling | Headroom % |
|---|---|---:|---:|---:|---:|---:|
| bridges | field | 0.030429667606940606 | 0.05277520681927982 | 0.12231002688616892 | 0.044 | 30.842 |
| bridges | erased | 0.0529801596439102 | 0.0752105112146758 | 0.15355824063256698 | 0.062 | 14.548 |
| bridges | gain | 0.00629481435495045 | 0.0073413304170738295 | 0.008861719474683127 | 0.00935 | 32.676 |
| bridges | weights | 1.4586032381324426e-05 | 3.55430877379838e-05 | 4.740001729516721e-05 | 1.98e-05 | 26.333 |
| transients | field | 0.025022219535707366 | 0.05445813802484501 | 0.11985094827169199 | 0.044 | 43.131 |
| transients | erased | 0.04039086269319678 | 0.06475204353358237 | 0.1672775134852361 | 0.062 | 34.853 |
| transients | gain | 0.006301365969526148 | 0.007533672545246009 | 0.011770058412347392 | 0.00935 | 32.606 |
| transients | weights | 1.4582157826056876e-05 | 3.776135480705438e-05 | 6.548400524420372e-05 | 1.98e-05 | 26.353 |
| outages | field | 0.027764991883641676 | 0.05210401382974367 | 0.11656422868811286 | 0.044 | 36.898 |
| outages | erased | 0.04738912672763331 | 0.07264008253286779 | 0.18924970267750454 | 0.062 | 23.566 |
| outages | gain | 0.0049828417151927306 | 0.006937355707556895 | 0.010664383309166263 | 0.00935 | 46.708 |
| outages | weights | 1.4411322895234454e-05 | 4.28503448245719e-05 | 6.054738090738749e-05 | 1.98e-05 | 27.216 |
| delay | field | 0.026368752960357133 | 0.05530233145594142 | 0.10323167867889191 | 0.044 | 40.071 |
| delay | erased | 0.04226097527251192 | 0.07093213031432664 | 0.12010520240112472 | 0.062 | 31.837 |
| delay | gain | 0.004952532927506697 | 0.006466497677361471 | 0.011169750239398063 | 0.00935 | 47.032 |
| delay | weights | 1.4298466452229868e-05 | 3.462835446412911e-05 | 5.424965728855716e-05 | 1.98e-05 | 27.786 |
| banks | field | 0.042131909667269124 | 0.09333801695076319 | 0.161107836269903 | 0.044 | 4.246 |
| banks | erased | 0.07907092237433352 | 0.11974821546112277 | 0.27446028856213395 | 0.062 | -27.534 |
| banks | gain | 0.006447240325404068 | 0.007779598176445275 | 0.010882714352488953 | 0.00935 | 31.046 |
| banks | weights | 2.3739687937044377e-05 | 8.823009670904648e-05 | 8.15850852533394e-05 | 1.98e-05 | -19.897 |
| rebound | field | 0.027053039690609286 | 0.0761674826329369 | 0.1255087591517958 | 0.044 | 38.516 |
| rebound | erased | 0.04428751715621415 | 0.106775814896318 | 0.15822139412915603 | 0.062 | 28.569 |
| rebound | gain | 0.00728234721943299 | 0.00801288364606622 | 0.010788147794079958 | 0.00935 | 22.114 |
| rebound | weights | 1.622152294586048e-05 | 5.481735781380945e-05 | 5.9824304971772325e-05 | 1.98e-05 | 18.073 |
| dispersion | field | 0.029555489208366773 | 0.0710366203877784 | 0.14644982795980369 | 0.044 | 32.828 |
| dispersion | erased | 0.052217144609445425 | 0.0951902914215315 | 0.21971782373219517 | 0.062 | 15.779 |
| dispersion | gain | 0.003824293805344178 | 0.0029604382869246482 | 0.00796007332950426 | 0.00935 | 59.098 |
| dispersion | weights | 1.3826703194298871e-05 | 4.5932566316532975e-05 | 9.808360550376436e-05 | 1.98e-05 | 30.168 |
| dense | field | 0.02987955807168795 | 0.05362370923047349 | 0.20633142325949086 | 0.044 | 32.092 |
| dense | erased | 0.053472723148156605 | 0.06782193712000498 | 0.2903704900862528 | 0.062 | 13.754 |
| dense | gain | 0.006818326971750757 | 0.007512538087287034 | 0.01238522312795944 | 0.00935 | 27.077 |
| dense | weights | 1.5624585158438907e-05 | 4.159001228071204e-05 | 0.00012663271878961466 | 1.98e-05 | 21.088 |
| eye | field | 0.02847920546523453 | 0.05934598985277225 | 0.19563637799730949 | 0.044 | 35.275 |
| eye | erased | 0.04405469486957812 | 0.06928181024357286 | 0.316814532174171 | 0.062 | 28.944 |
| eye | gain | 0.006076270332462273 | 0.007172793230912844 | 0.013138402098780751 | 0.0107 | 43.212 |
| eye | weights | 2.1763310854659113e-05 | 5.276734229441776e-05 | 0.0001473078773063899 | 1.98e-05 | -9.916 |
| muscle | field | 0.03152561601427722 | 0.0725642470131275 | 0.09655718683643183 | 0.044 | 28.351 |
| muscle | erased | 0.051737351080799805 | 0.09606532317225921 | 0.12202440458875166 | 0.062 | 16.553 |
| muscle | gain | 0.006474854171138716 | 0.00801167012129648 | 0.008610526339341895 | 0.0107 | 39.487 |
| muscle | weights | 1.4833868536230222e-05 | 5.188472514959158e-05 | 5.032346214442195e-05 | 1.98e-05 | 25.081 |
| dual | field | 0.027802081311489788 | 0.07270318487801072 | 0.10219810461112117 | 0.044 | 36.813 |
| dual | erased | 0.04234078010156054 | 0.08494001658423352 | 0.14025087578333337 | 0.062 | 31.708 |
| dual | gain | 0.00601938507346507 | 0.007581287130398741 | 0.008542879183296099 | 0.0107 | 43.744 |
| dual | weights | 1.665714561914071e-05 | 6.344199103880199e-05 | 5.0222648094902283e-05 | 1.98e-05 | 15.873 |
| combined | field | 0.050405453030607034 | 0.08456082038308768 | 0.2130647456903364 | 0.058 | 13.094 |
| combined | erased | 0.09026993922939816 | 0.13197507003554265 | 0.32402330142479463 | 0.086 | -4.965 |
| combined | gain | 0.008036321167133731 | 0.00948570093916039 | 0.017080494029188972 | 0.0107 | 24.894 |
| combined | weights | 2.4164017820897106e-05 | 5.545136665130003e-05 | 0.00016090112719880774 | 2.45e-05 | 1.371 |
| pooled | field | 0.03215866495369099 | 0.06781289436857964 | 0.14796798764260846 | 0.04 | 19.603 |
| pooled | erased | 0.05539898385501378 | 0.09047092277071393 | 0.2188376155325815 | 0.0578 | 4.154 |
| pooled | gain | 0.006218673101351969 | 0.007380238162026323 | 0.011249495163746659 | 0.00845 | 26.406 |
| pooled | weights | 1.7451326652363178e-05 | 5.238454435496615e-05 | 9.205016234148277e-05 | 1.7e-05 | -2.655 |
