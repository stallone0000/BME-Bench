# Role B independent verification

**Needs Role A repair.** The submitted oracle failed the original volume bound and cannot fit a zero initial discharge. The shipped solution and public contract are unchanged.

## Public review and freeze

All 11 public SHA-256 values matched the handoff. No paper identifiers, personal names, source links, host paths or mirrors were found. The institutional MIT notice remains. The authorized physics-robotics arm64 image inherits root. This CPU task retains regional fitting, pressure relaxation and tracer storage. After freezing I checked the local upstream checkout at commit 771c25bea63457ec9bb53e37e1c31a7c3f157e16 and its scalar discharge and tracer routines against the batched model conventions.

I moved the prior verifier aside unread and wrote the replacement from the public materials. The freeze manifest is in `b-controls/frozen.sha256`. The original tests are preserved under `b-controls/original-tests`. No previous-round winner was identified.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Verifier seconds | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 0.0 | 4 | 2 | 4.958193 | 0 |
| nop | 0.0 | 0 | 1 | 0.809890 | 0 |

The 600 s budget exceeds four times the early oracle exit. Full native timing and oracle headroom remain uncertified. The private probe took approximately 127.66 s from results file creation to final write (four times this duration is 510.64 s). Both trials ran in the main Docker container. The job artifacts are under `synth/b-verify-jobs` with the task ID and agent suffix. Rerun `bash "$a/b-controls/native.sh"` from the repository root with a set to the task authoring directory. This replaces both job directories.

## Reproducible failures

Indices for strips, regions and batches start at zero. Regime numbers start at one. Run `bash witness.sh` in `b-controls` after building the image as described below. See `witness.log`.

| Witness | Truth | Oracle | Strong | Contract |
|---|---:|---:|---:|---|
| Regime 1 batch 0 strip 16 region 3, V | 11.912313975178105 | 13.853453318610004 | 13.0 | 0.18 through 13 |
| Regime 1 batch 0, volumes above 13 | 0 | 2 | 0 | 0 |
| Regime 6, failed batches | 0 | 5 | 0 | 0 |

1. Use `generate(0,0)` in `tests/phantom.py`. The seed components are 137, 73149, 0, 0. The prior-weighted conversion in `solution/fit.py` returns an unconstrained V from the fitted transit time and F. Batch 3 also fails. Enforce all seven output bounds during conversion, preferably preserving the fitted V/F where feasible.
2. Use `generate(5,0)` with reset [0, 3, 2.3]. The third reset differs from the first and the response denominator is positive. At frame zero the oracle divides by g = 0 in its drive and sensitivity calculations. Nonfinite estimates eventually cause a broadcasting exception in the tracer routine. Apply the 0.02 floor in the fitted dynamics and use the corresponding derivative where the floor is active.

## Workload and scoring

The full suite has 139 checks. Source integrity contributes one, each regime contributes five batch checks and six error limits, and the pool contributes six limits. Every check is mandatory. A failed batch stops grading after its regime. The contract gives each region, batch and regime equal weight at its respective level. Passage uses the time-dependent arterial weights. No additional scoring weights were introduced.

Each of 60 independently seeded phantoms has 36 strips, 32 regions and 60 frames, with two observed runs and one pressure challenge. The generator varies pulse shape, recirculation, late vessel returns, hypoperfusion, collateral delays, vascular fraction, mixing, drift, coherent motion and missing frames. These acquisition settings are independent choices within the published family. Width is the center of a jittered interval. Neighbor is the mean single-side mixing coefficient before edge correction. Motion is the nominal fraction of affected frames during passage.

| Regime | dt | Width | Recirc. | Noise | Neighbor | Drop | Motion | h center | Initial ratios | tau range | Lesion size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| 1 | 1.0 | 1.05 | 0.12 | 0.003 | 0.06 | 0.01 | 0.02 | 0.1 | (0.12, 2.5, 3.0) | (7, 19) | 8 |
| 2 | 0.85 | 1.48 | 0.25 | 0.004 | 0.09 | 0.05 | 0.08 | 0.16 | (0.25, 2.1, 2.8) | (6, 23) | 12 |
| 3 | 1.0 | 0.91 | 0.32 | 0.0025 | 0.05 | 0.02 | 0.02 | 0.07 | (0.08, 2.8, 1.6) | (6, 20) | 9 |
| 4 | 0.9 | 1.22 | 0.09 | 0.0035 | 0.1 | 0.04 | 0.05 | 0.18 | (0.16, 2.6, 3.2) | (6, 22) | 10 |
| 5 | 0.8 | 1.98 | 0.33 | 0.0035 | 0.08 | 0.04 | 0.06 | 0.12 | (0.1, 2.7, 2.0) | (7, 24) | 14 |
| 6 | 1.0 | 0.96 | 0.21 | 0.0025 | 0.06 | 0.02 | 0.03 | 0.14 | (0.0, 3.0, 2.3) | (8, 20) | 6 |
| 7 | 0.85 | 1.62 | 0.36 | 0.004 | 0.12 | 0.06 | 0.09 | 0.2 | (0.16, 2.4, 3.0) | (6, 24) | 13 |
| 8 | 0.95 | 1.12 | 0.11 | 0.003 | 0.07 | 0.03 | 0.045 | 0.08 | (0.12, 2.5, 2.0) | (7, 21) | 11 |
| 9 | 0.9 | 1.15 | 0.28 | 0.0045 | 0.13 | 0.09 | 0.12 | 0.17 | (0.2, 2.4, 3.1) | (5, 25) | 15 |
| 10 | 0.8 | 1.63 | 0.16 | 0.003 | 0.09 | 0.05 | 0.08 | 0.09 | (0.08, 2.8, 2.1) | (7, 23) | 12 |
| 11 | 1.0 | 1.02 | 0.35 | 0.0025 | 0.06 | 0.02 | 0.03 | 0.15 | (0.15, 2.7, 3.0) | (6, 21) | 9 |
| 12 | 0.85 | 1.35 | 0.22 | 0.0045 | 0.11 | 0.08 | 0.1 | 0.11 | (0.28, 2.2, 2.9) | (5, 25) | 14 |

The grader hashes the two submitted sources against the starter and verifies all three fixed files. Each batch runs in a fresh isolated Python interpreter with a distinct unprivileged UID and a new output directory. It checks function execution, input preservation, array shapes, dtypes, finiteness, normalization, bounds, all state and map values against independent replay and the central-volume identity. The parent reads fixed-length binary arrays. Missing samples and uncensored priors are valid inputs. The contract specifies no handling for malformed acquisitions, so malformed submissions and outputs are rejected without adding invalid input cases. The monitor samples combined resident memory of the grader and workers against 3 GiB. It cannot guarantee detection of transient peaks or deliberate sandbox evasion. GPU checks do not apply.

## Controls

Build from the task directory with `docker build -t bmebench-b-bme-137-miccai-hemopic-a-physics-informed:verify environment`. From `b-controls` run `bash run.sh nop standalone-bypass naive strong` and `bash probe.sh`. Manual runs use offline disposable containers.

| Control | Passed | Failed | Reward |
|---|---:|---:|---:|
| nop | 0 | 1 | 0.0 |
| standalone-bypass | 1 | 5 | 0.0 |
| naive | 61 | 78 | 0.0 |
| strong | 137 | 2 | 0.0 |
| repair-probe | 139 | 0 | 1.0 |

The starter fails the change check. The standalone program produces independent surrogate maps but lacks the two integration hooks. The static control uses median vessels, clipped priors and constant relaxation, amplitude and vascular fraction. The strong solver fits gamma pulses after robust row rejection, fills dropouts, inverts the moving spatial mixture by Jacobi iteration, and jointly fits two runs with robust damped Gauss–Newton, finite differences, drift terms and Gaussian priors. It combines flow and volume priors in log space and enforces all bounds.

Strong solver missed 2 limits across 2 groups. regime-09 Arrival, regime-12 Arrival

## Numerical comparison

The official oracle has no valid pooled score. The raw column comes from private diagnostic replays with the output-bound rejection changed to logging. These numbers are descriptive only. Run `bash replay.sh` for these diagnostics. The first replay reaches regime 6 and the second resumes at regime 7. A dash means the oracle produced no score. The private probe applies a discharge floor and clips the seven outputs using `probe.sh`, then runs the unmodified frozen tests. Its headroom is 100 × (limit − error) / limit. All decisions use unrounded values. Full batch records are in the respective control logs.

| Group | Axis | Raw oracle | Strong | Ceiling | Repair probe | Probe headroom |
|---|---|---:|---:|---:|---:|---:|
 | regime-01 | Passage | 0.01019749827989381 | 0.018339867913296972 | 0.0295 | 0.010206417574973889 | 65.40% | 
 | regime-01 | Transit | 0.009933820184221294 | 0.014100815580381615 | 0.0311 | 0.009955418934993425 | 67.99% | 
 | regime-01 | Storage | 0.013183856761170076 | 0.018796870220314392 | 0.0484 | 0.013183856761170076 | 72.76% | 
 | regime-01 | Arrival | 0.04016882928596115 | 0.08539770509748904 | 0.0892 | 0.04016882928596115 | 54.97% | 
 | regime-01 | Response | 0.017707475052636094 | 0.024565196189129026 | 0.0708 | 0.017722917735252815 | 74.97% | 
 | regime-01 | Flow | 0.0611874205756873 | 0.06273859488427239 | 0.0812 | 0.0611874205756873 | 24.65% | 
 | regime-02 | Passage | 0.010518791539853332 | 0.020903616628581086 | 0.0409 | 0.01052898684843097 | 74.26% | 
 | regime-02 | Transit | 0.014633813856847856 | 0.020821710379197424 | 0.0483 | 0.01465248830483791 | 69.66% | 
 | regime-02 | Storage | 0.021826792429549012 | 0.035015681116895445 | 0.0765 | 0.021826792429549012 | 71.47% | 
 | regime-02 | Arrival | 0.043828096767388094 | 0.11487808511855949 | 0.1187 | 0.043828096767388094 | 63.08% | 
 | regime-02 | Response | 0.03201335987549963 | 0.04787770281062091 | 0.1485 | 0.03203677739325319 | 78.43% | 
 | regime-02 | Flow | 0.06099686450311078 | 0.0626614550591098 | 0.0872 | 0.06099686450311078 | 30.05% | 
 | regime-03 | Passage | 0.00861748063189388 | 0.013541063004376927 | 0.0261 | 0.008626685226463215 | 66.95% | 
 | regime-03 | Transit | 0.00867482330007285 | 0.010338762990419347 | 0.0317 | 0.008695371332479388 | 72.57% | 
 | regime-03 | Storage | 0.01026844869321735 | 0.013818710181723825 | 0.0534 | 0.01026844869321735 | 80.77% | 
 | regime-03 | Arrival | 0.03904757475722313 | 0.0735680704737525 | 0.1041 | 0.03904757475722313 | 62.49% | 
 | regime-03 | Response | 0.01669598479906762 | 0.02157851384582922 | 0.0716 | 0.016707100018348624 | 76.67% | 
 | regime-03 | Flow | 0.06068230713908638 | 0.06096698525497117 | 0.0806 | 0.06068230713908638 | 24.71% | 
 | regime-04 | Passage | 0.011494214407330297 | 0.02147187561690973 | 0.035 | 0.011499383182708831 | 67.14% | 
 | regime-04 | Transit | 0.01308344544350747 | 0.01758312845058512 | 0.0408 | 0.013088880871631143 | 67.92% | 
 | regime-04 | Storage | 0.017909392367852692 | 0.029757957518801482 | 0.0675 | 0.017909392367852692 | 73.47% | 
 | regime-04 | Arrival | 0.03749756866519717 | 0.0879511346662844 | 0.0965 | 0.03749756866519717 | 61.14% | 
 | regime-04 | Response | 0.024216520413488027 | 0.0369211595956616 | 0.0954 | 0.024221875107390593 | 74.61% | 
 | regime-04 | Flow | 0.061243530297924544 | 0.06225323123361879 | 0.0848 | 0.061243530297924544 | 27.78% | 
 | regime-05 | Passage | 0.0076699630524804385 | 0.013630660910342937 | 0.0451 | 0.007672462784935476 | 82.99% | 
 | regime-05 | Transit | 0.011997740092018224 | 0.019328573551028374 | 0.0441 | 0.012005711400336206 | 72.78% | 
 | regime-05 | Storage | 0.013019170837957386 | 0.020735920923121785 | 0.0672 | 0.013019170837957386 | 80.63% | 
 | regime-05 | Arrival | 0.0430919977001071 | 0.09383605446911028 | 0.213 | 0.0430919977001071 | 79.77% | 
 | regime-05 | Response | 0.02044291314957751 | 0.030614143217546286 | 0.1198 | 0.020446111153925698 | 82.93% | 
 | regime-05 | Flow | 0.05995144591924911 | 0.06304725299558707 | 0.0852 | 0.05995144591924911 | 29.63% | 
 | regime-06 | Passage | — | 0.013010131415717918 | 0.0305 | 0.008488528889700534 | 72.17% | 
 | regime-06 | Transit | — | 0.010961338120422671 | 0.0333 | 0.00858147384176727 | 74.23% | 
 | regime-06 | Storage | — | 0.014612377712478775 | 0.0515 | 0.010208532625090713 | 80.18% | 
 | regime-06 | Arrival | — | 0.053554969004198164 | 0.0911 | 0.030405114541716856 | 66.62% | 
 | regime-06 | Response | — | 0.01856015114856068 | 0.0601 | 0.013601559979111008 | 77.37% | 
 | regime-06 | Flow | — | 0.06095629466461733 | 0.0817 | 0.06073146936595229 | 25.67% | 
 | regime-07 | Passage | 0.01016625319229492 | 0.021306885450360753 | 0.0431 | 0.01017557045168307 | 76.39% | 
 | regime-07 | Transit | 0.016205603226488403 | 0.02693424589588478 | 0.0502 | 0.016225616164814195 | 67.68% | 
 | regime-07 | Storage | 0.020844417656375132 | 0.03703677506511417 | 0.0783 | 0.020844417656375132 | 73.38% | 
 | regime-07 | Arrival | 0.042485529933126535 | 0.12642204319866535 | 0.1637 | 0.042485529933126535 | 74.05% | 
 | regime-07 | Response | 0.03279397920112265 | 0.0527102669512005 | 0.1279 | 0.032808885023090574 | 74.35% | 
 | regime-07 | Flow | 0.06212628924128834 | 0.06552731058865474 | 0.0886 | 0.06212628924128834 | 29.88% | 
 | regime-08 | Passage | 0.010645146019728753 | 0.02047729083415644 | 0.0319 | 0.010645146019728753 | 66.63% | 
 | regime-08 | Transit | 0.0105880330716255 | 0.014404134703817514 | 0.0366 | 0.0105880330716255 | 71.07% | 
 | regime-08 | Storage | 0.01338366257949756 | 0.021457522966258354 | 0.0526 | 0.01338366257949756 | 74.56% | 
 | regime-08 | Arrival | 0.04340480420176177 | 0.10250644670336044 | 0.1052 | 0.04340480420176177 | 58.74% | 
 | regime-08 | Response | 0.0195510695608374 | 0.029158845353302026 | 0.0899 | 0.0195510695608374 | 78.25% | 
 | regime-08 | Flow | 0.06050597556871168 | 0.061254510954711794 | 0.0822 | 0.06050597556871168 | 26.39% | 
 | regime-09 | Passage | 0.01678661932666719 | 0.03731712672177555 | 0.049 | 0.016786003017827855 | 65.74% | 
 | regime-09 | Transit | 0.02192892888181274 | 0.03598407479816538 | 0.0559 | 0.0219315285966146 | 60.77% | 
 | regime-09 | Storage | 0.03447955476440349 | 0.05982204967401885 | 0.0831 | 0.03447955476440349 | 58.51% | 
 | regime-09 | Arrival | 0.05595090842932465 | 0.17740542328773673 | 0.1216 | 0.05595090842932465 | 53.99% | 
 | regime-09 | Response | 0.05558207078052633 | 0.08691948140231072 | 0.1233 | 0.05558127303828385 | 54.92% | 
 | regime-09 | Flow | 0.06288672457308207 | 0.06894894311944526 | 0.0919 | 0.06288672457308207 | 31.57% | 
 | regime-10 | Passage | 0.008524238298792225 | 0.01676838483864837 | 0.0378 | 0.008525643364823301 | 77.45% | 
 | regime-10 | Transit | 0.010437928630772789 | 0.015007769437861798 | 0.0422 | 0.01044194182073935 | 75.26% | 
 | regime-10 | Storage | 0.011801685379796397 | 0.020546093018818223 | 0.0632 | 0.011801685379796397 | 81.33% | 
 | regime-10 | Arrival | 0.040645832705166064 | 0.09833506960757694 | 0.1548 | 0.040645832705166064 | 73.74% | 
 | regime-10 | Response | 0.017220559051337507 | 0.027658025037103257 | 0.108 | 0.017223088438143304 | 84.05% | 
 | regime-10 | Flow | 0.06115974565984246 | 0.06192096944762306 | 0.0844 | 0.06115974565984246 | 27.54% | 
 | regime-11 | Passage | 0.00734976654019297 | 0.01132186069664424 | 0.0274 | 0.007356474628085334 | 73.15% | 
 | regime-11 | Transit | 0.008438516156509337 | 0.010493419419911987 | 0.0349 | 0.008450559217075087 | 75.79% | 
 | regime-11 | Storage | 0.011124548297843626 | 0.015244101443822012 | 0.056 | 0.011124548297843626 | 80.13% | 
 | regime-11 | Arrival | 0.030765694256849264 | 0.05496986520646342 | 0.1077 | 0.030765694256849264 | 71.43% | 
 | regime-11 | Response | 0.016193410809679468 | 0.02104726495289872 | 0.0761 | 0.016204800051252292 | 78.71% | 
 | regime-11 | Flow | 0.061632367814859736 | 0.06194580947372745 | 0.0819 | 0.061632367814859736 | 24.75% | 
 | regime-12 | Passage | 0.01413776913624549 | 0.03267671811533418 | 0.0452 | 0.01413776913624549 | 68.72% | 
 | regime-12 | Transit | 0.01834363453335392 | 0.029985259970917704 | 0.0557 | 0.01834363453335392 | 67.07% | 
 | regime-12 | Storage | 0.02940759381976934 | 0.0496419630049207 | 0.0913 | 0.02940759381976934 | 67.79% | 
 | regime-12 | Arrival | 0.05626666639646148 | 0.18038212035102918 | 0.1402 | 0.05626666639646148 | 59.87% | 
 | regime-12 | Response | 0.0456564600037923 | 0.06932303541232679 | 0.1685 | 0.0456564600037923 | 72.90% | 
 | regime-12 | Flow | 0.06270940698546146 | 0.06696075841900262 | 0.0916 | 0.06270940698546146 | 31.54% | 
 | pool | Passage | — | 0.020063790178845426 | 0.0363 | 0.010387422593800561 | 71.38% | 
 | pool | Transit | — | 0.018828602774882807 | 0.0415 | 0.01274672150752233 | 69.29% | 
 | pool | Storage | — | 0.02804050190385733 | 0.0649 | 0.01728813801771023 | 73.36% | 
 | pool | Arrival | — | 0.10410058226535217 | 0.1238 | 0.041963218136690274 | 66.10% | 
 | pool | Response | — | 0.03891114882637414 | 0.1036 | 0.02598015979189014 | 74.92% | 
 | pool | Flow | — | 0.06326517634127844 | 0.084 | 0.06131779563702134 | 27.00% | 

Minimum probe headroom was 24.65% on regime-01 Flow.
