# Round 0 independent verification

**Ready for C.** Native Harbor passed the oracle and rejected nop without exceptions. The independent joint solver passed all 78 gates with maximum absolute loss difference 2.78e-17 against the oracle. All four negative controls earned zero. This is the repair of round 0. There is no prior round winner.

## Scope and independence

All nine public hashes matched PUBLIC-HANDOFF.md. Manual inspection found no identifying paper, host, account or repository references in the public files. The authorized compbio-gpu arm64 base inherits root. The contract and zero GPU allocation specify CPU execution. No scoring ambiguity surfaced.

The previous tests and B records were moved unopened to blind-backup.X89eRe. I derived the simulator, grader and joint calibration model from the public contract and froze the five test files in b-controls/freeze.sha256 before starting Harbor or reading the solution. The calibration model explicitly integrates the two parental orientations and primary offset for each sibling-state pair, then performs joint forward and backward inference.

After freezing, I checked upstream revision e12aca6b49ee7208952467db4a2a9e2f79b98efb. The installed operators retain sibling subset enumeration, complementation and transition distances from code/inheritance_vectors/viterbi.py and specialize the two assignments in pipelines/tandem-repeats/helpers/consistency.py to pure repeats. The oracle consumes the residuals, marker memberships, sibling states and transition distances.

## Execution and workloads

Harbor runs /tests/test.sh in the main container. The script initializes failure results and cleans its temporary directory on exit. The grader checks the driver and prefix hashes and file type and size. Only three regular submission files are staged. An unprivileged worker with single-threaded numerical libraries receives fresh read-only arrays, invokes panel.run and returns fixed-size binary predictions. The parent retains all truth, samples peak RSS every 50 ms, checks final child high water usage and enforces the 580 s deadline from staging. Code-object checks and profiling verify the installed operators ran. Tracing alone cannot prove how much a submission relied on each intermediate.

Each panel must meet the shape, finiteness, probability, interval, simplex and depth rules. The private negative.py check exercised all 72 generated inputs and rejected seven malformed predictions. Malformed raw panels are outside the interface. The grader counts 72 panel checks and 13 groups of six gates. Every check is mandatory. Losses use summed denominators and chromosome-specific motif groups. The random seed is [87139, regime index, replicate] in cohort.py order, with six replicates per regime.

| Regime | Stress |
|---|---|
| linked | Tight linkage and the two-row, two-sibling boundary |
| phase | Frequent shared marker reversals |
| sparse | 55% marker missingness |
| hotspots | Sixfold changes in switch probability |
| stutter | Shared offsets and broad primary length errors |
| dropout | Repeated sampling from one homolog |
| confirmation | Sparse orthogonal calls |
| uninformative | Ties, cross-parent collisions and uncertain orientation |
| maternal | Predominantly maternal events |
| paternal | Predominantly paternal events |
| no_desc | No offspring confirmation |
| blackout | Central half of each chromosome lacks markers |

## Harbor 0.28.0 and Docker replays

| Run | Reward | Cases passed | Cases failed | Gates passed | Gates failed or blocked | Verify seconds | Peak worker KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Harbor oracle | 1.0 | 85 | 0 | 78 | 0 | 7.588173 | 75484 |
| Harbor nop | 0.0 | 0 | 85 | 0 | 78 | 0.819918 | 30344 |
| nop | 0.0 | 0 | 85 | 0 | 78 | 0.186696 | 30520 |
| standalone-bypass | 0.0 | 0 | 85 | 0 | 78 | 0.001121 | 0 |
| static | 0.0 | 72 | 13 | 12 | 66 | 0.907286 | 36296 |
| strong | 0.0 | 81 | 4 | 70 | 8 | 2.312055 | 74544 |
| joint | 1.0 | 85 | 0 | 78 | 0 | 25.358556 | 63824 |

Both native runs recorded zero exceptions. Harbor times use the trial verifier timestamps. Manual times use the grader clock. The 600 s timeout is 79.07 times native oracle verification. The worker limit is 3,145,728 KiB.

Nop reaches the starter exception. The compilable standalone driver estimates inheritance directly from markers and fails driver integrity. The static control uses nearest primary residuals and unsmoothed markers. The strong baseline uses exact observation probabilities and two passes of four-state child smoothing. The first pass supplies flanking marker evidence for other siblings. Their likelihoods update all 48 combinations of shared phase, orientation and bias for each focal child. The second pass integrates these weights with repeat evidence, producing coherent edge and event marginals. It passes all hard constraints but fails both inheritance and crossover in phase, hotspots, blackout and pooled.

## Reproduction and gate details

From the repository root run bash authoring/bme-130-nature-human-de-novo-mutation-rate/b-controls/native.sh and bash authoring/bme-130-nature-human-de-novo-mutation-rate/b-controls/replay.sh nop standalone-bypass static strong joint. Run python3 authoring/bme-130-nature-human-de-novo-mutation-rate/b-controls/report.py to validate the records. Native logs are under synth/b-verify-jobs/bme-130-nature-human-de-novo-mutation-rate-{oracle,nop}. The phase counterexample uses generate('phase', j) for j from 0 through 5. Sum the six numerator and denominator arrays before division.

Headroom is 100 × (1 − loss / ceiling). Comparisons use unrounded values.

| Scope | Axis | Oracle | Strong | Ceiling | Oracle headroom | Strong result |
|---|---|---:|---:|---:|---:|---|
| pooled | inheritance | 0.0011516178428423321 | 0.003734338190451826 | 0.00167 | 31.04% | fail |
| pooled | crossover | 0.0022080357177335047 | 0.0040534376832054835 | 0.00311 | 29.00% | fail |
| pooled | event | 0.071088201886159288 | 0.071637247262632209 | 0.102 | 30.31% | pass |
| pooled | false_discovery | 0.10533178788756882 | 0.10620369025134389 | 0.155 | 32.04% | pass |
| pooled | miss | 0.25458715596330272 | 0.25736359246740703 | 0.425 | 40.10% | pass |
| pooled | rate | 0.004408899248763953 | 0.0044418385078489418 | 0.0054 | 18.35% | pass |
| linked | inheritance | 0.00036329587905610961 | 0.00041157449560164582 | 0.0029 | 87.47% | pass |
| linked | crossover | 0.00073558984954742214 | 0.00082706557629243953 | 0.00515 | 85.72% | pass |
| linked | event | 0.091603856629370817 | 0.091569677803046839 | 0.14 | 34.57% | pass |
| linked | false_discovery | 0.14989293361884368 | 0.14989293361884368 | 0.248 | 39.56% | pass |
| linked | miss | 0.33164983164983164 | 0.33164983164983164 | 0.655 | 49.37% | pass |
| linked | rate | 0.0043606760553915576 | 0.0043484603437637104 | 0.0077 | 43.37% | pass |
| phase | inheritance | 0.0013441789620577463 | 0.027169061121715278 | 0.0029 | 53.65% | fail |
| phase | crossover | 0.0022580248616195422 | 0.01689262775038999 | 0.00515 | 56.15% | fail |
| phase | event | 0.059405873899114739 | 0.062448547193376398 | 0.14 | 57.57% | pass |
| phase | false_discovery | 0.088285229202037352 | 0.093696763202725727 | 0.248 | 64.40% | pass |
| phase | miss | 0.21145374449339208 | 0.21879588839941264 | 0.655 | 67.72% | pass |
| phase | rate | 0.0041899012562635982 | 0.0042075782272541816 | 0.0077 | 45.59% | pass |
| sparse | inheritance | 0.0016297577483638922 | 0.0017238728788667736 | 0.0029 | 43.80% | pass |
| sparse | crossover | 0.0028933958108752094 | 0.0030786872246264686 | 0.00515 | 43.82% | pass |
| sparse | event | 0.072593369126370058 | 0.072601177730461014 | 0.14 | 48.15% | pass |
| sparse | false_discovery | 0.11345218800648298 | 0.11363636363636363 | 0.248 | 54.25% | pass |
| sparse | miss | 0.25170998632010944 | 0.25307797537619697 | 0.655 | 61.57% | pass |
| sparse | rate | 0.0045751412175756246 | 0.0046690903659079817 | 0.0077 | 40.58% | pass |
| hotspots | inheritance | 0.0015675284705442525 | 0.0035146873847206575 | 0.0029 | 45.95% | fail |
| hotspots | crossover | 0.0030990993474327051 | 0.0051939554170220958 | 0.00515 | 39.82% | fail |
| hotspots | event | 0.066248975466788804 | 0.066213512883666212 | 0.14 | 52.68% | pass |
| hotspots | false_discovery | 0.08469539375928678 | 0.083333333333333329 | 0.248 | 65.85% | pass |
| hotspots | miss | 0.20822622107969152 | 0.20822622107969152 | 0.655 | 68.21% | pass |
| hotspots | rate | 0.0050897341835564212 | 0.0050888102815180008 | 0.0077 | 33.90% | pass |
| stutter | inheritance | 0.00073739959829646773 | 0.00073598387101418466 | 0.0029 | 74.57% | pass |
| stutter | crossover | 0.0014835020867725241 | 0.0014806484129645464 | 0.00515 | 71.19% | pass |
| stutter | event | 0.058773262768831165 | 0.058775569260541054 | 0.14 | 58.02% | pass |
| stutter | false_discovery | 0.094155844155844159 | 0.094155844155844159 | 0.248 | 62.03% | pass |
| stutter | miss | 0.19480519480519481 | 0.19480519480519481 | 0.655 | 70.26% | pass |
| stutter | rate | 0.0057804889229939845 | 0.0057779547011434932 | 0.0077 | 24.93% | pass |
| dropout | inheritance | 0.00099335682363533716 | 0.0010051479774393106 | 0.0029 | 65.75% | pass |
| dropout | crossover | 0.001932538340696848 | 0.001956624121335009 | 0.00515 | 62.47% | pass |
| dropout | event | 0.073495634577553579 | 0.073843101983157758 | 0.14 | 47.50% | pass |
| dropout | false_discovery | 0.14319809069212411 | 0.14558472553699284 | 0.248 | 42.26% | pass |
| dropout | miss | 0.3436928702010969 | 0.34552102376599636 | 0.655 | 47.53% | pass |
| dropout | rate | 0.0044990982076216447 | 0.0044991766793910327 | 0.0077 | 41.57% | pass |
| confirmation | inheritance | 0.00057162529987915946 | 0.00062128674469913154 | 0.0029 | 80.29% | pass |
| confirmation | crossover | 0.0011533858358744736 | 0.0012520596893752206 | 0.00515 | 77.60% | pass |
| confirmation | event | 0.066380785753757984 | 0.066383224506322391 | 0.14 | 52.59% | pass |
| confirmation | false_discovery | 0.097251585623678652 | 0.097251585623678652 | 0.248 | 60.79% | pass |
| confirmation | miss | 0.28595317725752506 | 0.28595317725752506 | 0.655 | 56.34% | pass |
| confirmation | rate | 0.0037096327619029028 | 0.0037156583357330075 | 0.0077 | 51.82% | pass |
| uninformative | inheritance | 0.001073604756378393 | 0.0010860404379187073 | 0.0029 | 62.98% | pass |
| uninformative | crossover | 0.0020807965428189979 | 0.0021130763900032859 | 0.00515 | 59.60% | pass |
| uninformative | event | 0.078981073583993963 | 0.079109645191371453 | 0.14 | 43.58% | pass |
| uninformative | false_discovery | 0.094619666048237475 | 0.092936802973977689 | 0.248 | 61.85% | pass |
| uninformative | miss | 0.29275362318840581 | 0.29275362318840581 | 0.655 | 55.30% | pass |
| uninformative | rate | 0.0045392286460484554 | 0.0045596408929723473 | 0.0077 | 41.05% | pass |
| maternal | inheritance | 0.0013080293342325406 | 0.0015692752977862589 | 0.0029 | 54.90% | pass |
| maternal | crossover | 0.0025521382009522464 | 0.0029903912029299968 | 0.00515 | 50.44% | pass |
| maternal | event | 0.073165184490189786 | 0.073602129185173726 | 0.14 | 47.74% | pass |
| maternal | false_discovery | 0.10993975903614457 | 0.11295180722891567 | 0.248 | 55.67% | pass |
| maternal | miss | 0.23840206185567012 | 0.24097938144329897 | 0.655 | 63.60% | pass |
| maternal | rate | 0.0039680693920428655 | 0.003938367200726536 | 0.0077 | 48.47% | pass |
| paternal | inheritance | 0.0011854296831108509 | 0.0018539305393907581 | 0.0029 | 59.12% | pass |
| paternal | crossover | 0.0023819183464969486 | 0.0029379254946570892 | 0.00515 | 53.75% | pass |
| paternal | event | 0.079384100292096665 | 0.079777958675797067 | 0.14 | 43.30% | pass |
| paternal | false_discovery | 0.10241820768136557 | 0.10384068278805121 | 0.248 | 58.70% | pass |
| paternal | miss | 0.24340527577937651 | 0.2446043165467626 | 0.655 | 62.84% | pass |
| paternal | rate | 0.0048377989279082432 | 0.0048423285905116274 | 0.0077 | 37.17% | pass |
| no_desc | inheritance | 0.001211709383134391 | 0.0016730017487320331 | 0.0029 | 58.22% | pass |
| no_desc | crossover | 0.0023331560001554814 | 0.0030726564082087212 | 0.00515 | 54.70% | pass |
| no_desc | event | 0.072281564621859667 | 0.072312465329514297 | 0.14 | 48.37% | pass |
| no_desc | false_discovery | 0.12938596491228072 | 0.12938596491228072 | 0.248 | 47.83% | pass |
| no_desc | miss | 0.3107638888888889 | 0.3107638888888889 | 0.655 | 52.56% | pass |
| no_desc | rate | 0.0033348342262214778 | 0.0033367805649037936 | 0.0077 | 56.69% | pass |
| blackout | inheritance | 0.0017387030525555149 | 0.0037778247075769284 | 0.0029 | 40.04% | fail |
| blackout | crossover | 0.0034052146128864843 | 0.0068447054970557936 | 0.00515 | 33.88% | fail |
| blackout | event | 0.062886404158161505 | 0.065143383335046795 | 0.14 | 55.08% | pass |
| blackout | false_discovery | 0.08600583090379009 | 0.086309523809523808 | 0.248 | 65.32% | pass |
| blackout | miss | 0.20229007633587787 | 0.21882951653944022 | 0.655 | 69.12% | pass |
| blackout | rate | 0.0039885905234944849 | 0.0042743823583553178 | 0.0077 | 48.20% | pass |
