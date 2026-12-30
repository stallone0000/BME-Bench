# Independent grading report

**Disposition — needs_a_repair.** The balanced classical control earned 1.0 in two fresh builds. All numerical errors and scores matched exactly across repetitions. The frozen suite does not discriminate reliably at the published limits.

## Independence and execution

The initial public manifest matched all 17 files. Review found no paper identifiers, personal bylines, source links, host identifiers or private paths in the public files. The license retains the institutional copyright. The authorized ARM64 base starts as root. The CPU specification agrees with zero GPUs. I set the Harbor environment network mode to no-network after discovering the default was public. This changes the handoff hash for task.toml.

The existing tests were moved unopened to pre-b-tests. I froze the replacement suite in b-controls/frozen.sha256 before inspecting the solution. No prior round strategy was supplied. The actual C++ tree and Skygrid implementations feed an event sweep through the fixed driver. The verifier hashes protected files, compiles in a fresh directory, and applies a syscall filter before candidate initialization. It restricts file opening, networking and process creation. This is defense in depth and cannot prove the absence of arbitrary compiler or runtime exploits.

Every case runs in its own process with a 2 GiB address limit, 32 MiB output cap and 30 second timeout. Compilation has 100 seconds. Invalid output dimensions, nonfinite values, malformed indices, duplicates, excess output and crashes fail closed. The contract gives no behavior for malformed biological inputs, so all generated inputs are valid.

## Reference and scoring

Twelve seeds use 801703 + 919 times the zero-based case number. Descendant masks locate marks before masking. A reverse index pass propagates terminal bits and lineage labels. The evaluator splits at knots and integrates the reciprocal curve analytically for both the labelled coalescent likelihood and the visible bundle probability recurrence. It checks the simplex, all coordinates and every log ratio. Full corrected weights center dispersion. The three prefix penalties have equal weight, as do the twelve cases in the pooled row. The 14 mandatory checks are integration, 12 ensembles and the pooled result.

The rows below cover step boundaries, interpolation, staggered sampling, subtree masking, dense flips including 256 on one edge, overlapping marks, coincident nodes, a population trough, low flip rates, large negative dates, nearly equal knot values and alternating curve types. Repeated probes occur throughout.

## Native Harbor 0.28.0

Both jobs ran through Docker under synth/b-verify-jobs using the task ID with the agent suffix. Durations use Harbor timestamps.

| Agent | Reward | Job seconds | Verifier seconds | Exceptions |
|---|---|---|---|---|
| oracle | 1.0 | 36.343469 | 19.852219 | 0 |
| nop | 0.0 | 22.132907 | 6.10262 | 0 |

The 600 second timeout is 30.22 times oracle verification time. Headroom below is 100 × (1 − measured / limit).

| Oracle check | Maximum error | Limit | Headroom |
|---|---|---|---|
| Log ratio | 4.011124765668228e-12 | 2e-08 | 99.9799% |
| Probability | 1.1102230246251565e-15 | 2e-09 | 99.9999% |
| Mass | 9.992007221626409e-16 | 1e-10 | 99.9990% |
| Range excursion | 0 | 1e-12 | 100.0000% |

## Discrimination controls

| Implementation | Pass | Fail | Reward |
|---|---|---|---|
| oracle | 14 | 0 | 1.0 |
| nop | 1 | 13 | 0.0 |
| standalone-bypass | 0 | 14 | 0.0 |
| decoupled | 1 | 13 | 0.0 |
| strong-competent-baseline | 11 | 3 | 0.0 |
| balanced | 14 | 0 | 1.0 |

The standalone driver compiled separately and emitted a fixed simplex and index list. Its protected driver change failed integration, so all dependent checks failed closed. The decoupled control computes the biological targets correctly and takes the first 4F draws. The untouched starter also matched the native nop results in a separate offline run.

Both competent controls use an independent parent-index MRCA walk, recursive marker propagation and the supplied density routine. Both construct weighted feature Gram matrices, use 24 seeded greedy starts with varied initial choices and repeatedly take the best improving single exchange across cache blocks or unused draws. The linear objective sums penalties divided by the applicable case limits. It fails dispersion in step knots, smooth growth and bottleneck. The balanced version sums squares of the same ratios. It passes every row without annealing, joint multi-swap moves or case-specific parameters.

The control sources and logs are in b-controls. Run bash b-controls/check.sh with the control directory name from the repository root using the full relative script path. For nop supply the absolute environment directory as the second argument.

## Full comparison

The last column gives oracle headroom. Values are unrounded Python double representations except percentages.

| Case | Axis | Oracle | Linear | Balanced | Ceiling | Margin |
|---|---|---|---|---|---|---|
| step knots | Lineage | 0.01722193624327763 | 0.019984412751620596 | 0.013661160031457792 | 0.038 | 54.68% |
| step knots | Marker | 0.007903821560386482 | 0.012852968799259866 | 0.008849203722783265 | 0.0475 | 83.36% |
| step knots | Dispersion | 0.06734706921593879 | 0.17586155964973907 | 0.12370306400088955 | 0.139 | 51.55% |
| step knots | Change | 0.013056402432145273 | 0.011290310562316629 | 0.014913952265640663 | 0.0374 | 65.09% |
| smooth growth | Lineage | 0.01751796904533252 | 0.028404014081583953 | 0.03105382599143819 | 0.0538 | 67.44% |
| smooth growth | Marker | 0.004588868019160396 | 0.005726827259226393 | 0.007822644286361152 | 0.0557 | 91.76% |
| smooth growth | Dispersion | 0.07894243538621085 | 0.25764908181694507 | 0.16305935710093267 | 0.1835 | 56.98% |
| smooth growth | Change | 0.016776283865848004 | 0.009890030399675051 | 0.01637321572664465 | 0.0365 | 54.04% |
| serial sampling | Lineage | 0.026526898231398765 | 0.01778532108571264 | 0.03785252382232221 | 0.0692 | 61.67% |
| serial sampling | Marker | 0.01070919730522072 | 0.026454959900564134 | 0.013480681773648875 | 0.0593 | 81.94% |
| serial sampling | Dispersion | 0.0936015849072405 | 0.17818165230763436 | 0.1296306671016263 | 0.27 | 65.33% |
| serial sampling | Change | 0.01994643670646713 | 0.03463652966071446 | 0.029543630792838088 | 0.0691 | 71.13% |
| masked ancestors | Lineage | 0.006355196428602068 | 0.0045739944738562134 | 0.009452857518946001 | 0.038 | 83.28% |
| masked ancestors | Marker | 0.007275195552469394 | 0.013526096692690196 | 0.010015578481337325 | 0.0475 | 84.68% |
| masked ancestors | Dispersion | 0.03247472754301823 | 0.09424311546334192 | 0.07217460118212189 | 0.139 | 76.64% |
| masked ancestors | Change | 0.010600066125967719 | 0.012281845979410509 | 0.011569782017444701 | 0.0374 | 71.66% |
| flip bursts | Lineage | 0.01390224664614347 | 0.027815871360140663 | 0.014204903742650538 | 0.0538 | 74.16% |
| flip bursts | Marker | 0.009990161524963348 | 0.0029632514796175146 | 0.006614287741158481 | 0.0557 | 82.06% |
| flip bursts | Dispersion | 0.05230246594412661 | 0.11685304054279615 | 0.07622176567105116 | 0.1835 | 71.50% |
| flip bursts | Change | 0.008823057816859145 | 0.007524109354529109 | 0.008659027603970342 | 0.0365 | 75.83% |
| nested sets | Lineage | 0.013781454211754819 | 0.020316920055410147 | 0.02417338856225473 | 0.0692 | 80.08% |
| nested sets | Marker | 0.010006564113156704 | 0.008171278059281787 | 0.008741270753947355 | 0.0593 | 83.13% |
| nested sets | Dispersion | 0.054018114024579254 | 0.1278928013764464 | 0.09456153998688421 | 0.27 | 79.99% |
| nested sets | Change | 0.008876347060799856 | 0.01572003511712505 | 0.020642137133104543 | 0.0691 | 87.15% |
| shared dates | Lineage | 0.014344149164014067 | 0.025759949529557236 | 0.021058160980020103 | 0.038 | 62.25% |
| shared dates | Marker | 0.009197153207727545 | 0.0036503765980539014 | 0.015833574307842477 | 0.0475 | 80.64% |
| shared dates | Dispersion | 0.060429584627415295 | 0.11887849930365703 | 0.09692682761778937 | 0.139 | 56.53% |
| shared dates | Change | 0.016340188695464688 | 0.022801835708975784 | 0.01337129405694235 | 0.0374 | 56.31% |
| bottleneck | Lineage | 0.01993142404269425 | 0.024600508565823048 | 0.031662902481080654 | 0.0538 | 62.95% |
| bottleneck | Marker | 0.009134911635346346 | 0.013984429194685124 | 0.013146178822148141 | 0.0557 | 83.60% |
| bottleneck | Dispersion | 0.05765209296115712 | 0.18968411311927316 | 0.13802284054921987 | 0.1835 | 68.58% |
| bottleneck | Change | 0.017732852970849682 | 0.014836148063570927 | 0.014831883237143505 | 0.0365 | 51.42% |
| sparse marker | Lineage | 0.016102713332416536 | 0.012653814670395653 | 0.02683957201853568 | 0.0692 | 76.73% |
| sparse marker | Marker | 0.009115109880696347 | 0.008228640181168267 | 0.005767649194137715 | 0.0593 | 84.63% |
| sparse marker | Dispersion | 0.05336894745637952 | 0.135854407263172 | 0.09698487617955952 | 0.27 | 80.23% |
| sparse marker | Change | 0.018629489363221 | 0.022559551098081554 | 0.027012931344515073 | 0.0691 | 73.04% |
| translated clock | Lineage | 0.016060382685160156 | 0.019644072218476163 | 0.02097867948756719 | 0.038 | 57.74% |
| translated clock | Marker | 0.0038753617766459844 | 0.0055661722385145 | 0.005705470505825357 | 0.0475 | 91.84% |
| translated clock | Dispersion | 0.051831164292187835 | 0.1356074011702162 | 0.07133183701131222 | 0.139 | 62.71% |
| translated clock | Change | 0.011948769253917968 | 0.008332732917258218 | 0.016124503341501725 | 0.0374 | 68.05% |
| near flat | Lineage | 0.019136757185813095 | 0.028864515762937196 | 0.013129319680949818 | 0.0538 | 64.43% |
| near flat | Marker | 0.011495391310274551 | 0.013488436772609596 | 0.010857621406010487 | 0.0557 | 79.36% |
| near flat | Dispersion | 0.07806272369708728 | 0.14485777749052087 | 0.13311308615296066 | 0.1835 | 57.46% |
| near flat | Change | 0.0189821271886803 | 0.019671940132235357 | 0.02135499342066603 | 0.0365 | 47.99% |
| mixed revisions | Lineage | 0.014844215122302627 | 0.016402277837348645 | 0.015468008093205912 | 0.0692 | 78.55% |
| mixed revisions | Marker | 0.01085807557629942 | 0.005933329096753221 | 0.012116964583861078 | 0.0593 | 81.69% |
| mixed revisions | Dispersion | 0.0739428575421119 | 0.15154871602028233 | 0.11945350911157743 | 0.27 | 72.61% |
| mixed revisions | Change | 0.01910627524489736 | 0.020088990262099194 | 0.021144209594093844 | 0.0691 | 72.35% |
| pooled | Lineage | 0.01631044519490917 | 0.020567139366071845 | 0.021627941867535735 | 0.0435 | 62.50% |
| pooled | Marker | 0.008679150955195601 | 0.010045563856035373 | 0.009912593798255142 | 0.0444 | 80.45% |
| pooled | Dispersion | 0.06283114729978777 | 0.15225934712700206 | 0.10959866430549371 | 0.161 | 60.97% |
| pooled | Change | 0.015068191393759846 | 0.01663617160466599 | 0.017961796711208792 | 0.0393 | 61.66% |

## Repair recommendation

Recalibrate the public quality limits and ensemble design together. Include the balanced control during calibration and validate on fresh independent cases. Require failure in at least two regimes while preserving at least 15% oracle margin. The current minimum panel margin is about 48%, well above the preferred 15–24% range. No limits or hidden workloads were changed after observing the oracle.
