# Independent round 3 verification

The public handoff matched all ten digests. The only URL was the anonymous license. I found no identifying information. Docker inspected the neuro-signal ARM64 base with its default user unset and the task inherits root. The repository adaptation includes the chronological covariance update, temporal convolution, electrode encoder, both transformer branches, learned spatial pooling and calibrated classifier. This CPU task requires their live execution.

I archived the pre-existing tests unopened and recorded the independent suite in `b-freeze-current.sha256` before opening the solution. The tests require both starter edits, byte-identical frozen assets and the original covariance AST. Each worker gets one packet through a pipe and must commit before the next. The grader checks the covariance call and its arguments, layer types, calibrated state, all six module traces and all three returned tensors. The parent independently checks the field subspace and spectrum, gain bounds and carry, chronological whitening, clean and submitted graph replay and confident signs. A shared root container assumes the documented prohibition on grader tampering.

## Workload

Seeds are 837911 + 997i for zero-based subject i in table order. Reset windows rotate across 2, 3 and 4 after window 0. The ordinary sessions emphasize bridge strength, sustained faults, eight-sample outages, long delays, eight-contact losses, lateral rebound, dispersed base gains and dense bridges with transients. Three more amplify eye, muscle or both witnesses with stronger coupling. Combined adds dense bridging, longer outages, wider losses and frequent faults. Quiet contacts are selected for observability. Each axis weights six windows equally per subject and all 72 equally in the pool. Every check is mandatory.

The independent audit in `b-controls/r3/audit.py` checked all 72 windows including bridge balance, witness span after delay, gain recurrence, noise strata, spectrum and spatial support. Clean RMS was 3.90084709–4.09809114 µV, condition number 1.93653179–3.11749633 and unavailable fraction 0.18002930–0.21899414. The contract specifies valid packets only. The malformed control returns float32 fields.

## Controls

The private round 2 Role B controls were replayed unchanged. Strong uses bounded L-BFGS-B with analytic gradients, four robust stages, inverse variance weighting, spectral regularization and full electronics carry. Winner uses the archived three-stage optimizer. Static removes witnesses and projects with unit gain. Bypass substitutes an energy decoder. Failure at a prerequisite leaves dependent checks failed. RSS includes the shell, supervisor, judge and workers sampled every 50 ms, so shorter spikes can escape detection.

| Run | Reward | Pass | Fail | Total | Internal seconds | Peak bytes | Harbor exceptions | Harbor verifier seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle | 1.0 | 77 | 0 | 77 | 58.77534190379083 | 1830903808 | 0 | 59.42226 |
| Nop | 0.0 | 1 | 76 | 77 | 1.7720577367581427 | 539394048 | 0 | 2.299509 |
| Bypass | 0.0 | 1 | 76 | 77 | 12.788227253127843 | 1616674816 | — | — |
| Static | 0.0 | 23 | 54 | 77 | 14.11367812519893 | 1686654976 | — | — |
| Strong | 1.0 | 77 | 0 | 77 | 76.05577650712803 | 1777704960 | — | — |
| Winner | 0.0 | 30 | 47 | 77 | 40.36870459886268 | 1780674560 | — | — |
| Malformed | 0.0 | 1 | 76 | 77 | 12.607282275799662 | 1623851008 | — | — |

## Fidelity

Headroom is 100 × (1 − oracle / ceiling). Values below 15% miss the release target. A negative value also fails the contract.

| Subject | Axis | Ceiling | Oracle | Headroom % | Strong | Winner |
|---|---|---:|---:|---:|---:|---:|
| bridging | field | 0.0371 | 0.022038012569599225 | 40.598 | 0.023074739976201197 | 0.09893418995002905 |
| bridging | erased | 0.0685 | 0.035464051408242214 | 48.228 | 0.037145717469711334 | 0.1506977302866388 |
| bridging | gain | 0.0105 | 0.004269779821210691 | 59.335 | 0.0053512576745473545 | 0.010240299722830437 |
| bridging | weights | 2.35e-05 | 1.0469459923007259e-05 | 55.449 | 1.1128177692367376e-05 | 3.8185564656468604e-05 |
| transients | field | 0.039 | 0.01782313241821245 | 54.3 | 0.023927367221016196 | 0.10535713802275817 |
| transients | erased | 0.07 | 0.027199205110275543 | 61.144 | 0.039576554730894394 | 0.16670695797307064 |
| transients | gain | 0.0105 | 0.003539285884944571 | 66.293 | 0.004796112325146933 | 0.00868982019289247 |
| transients | weights | 2.35e-05 | 8.436461095790386e-06 | 64.1 | 1.0737288632301322e-05 | 4.293763071902994e-05 |
| outages | field | 0.0371 | 0.017091359968290375 | 53.932 | 0.017873343166050264 | 0.14234431064905176 |
| outages | erased | 0.0685 | 0.03003970006861855 | 56.146 | 0.031083513998961945 | 0.26283136304433496 |
| outages | gain | 0.0105 | 0.003778069803190686 | 64.018 | 0.00442264784214803 | 0.006610653364608594 |
| outages | weights | 2.35e-05 | 7.686473609133735e-06 | 67.292 | 7.622860272680322e-06 | 5.406956305033154e-05 |
| delay | field | 0.0371 | 0.018773242783692117 | 49.398 | 0.020020796226270895 | 0.07572103053402933 |
| delay | erased | 0.0685 | 0.03023538817755543 | 55.861 | 0.032305674948516896 | 0.11502851789942657 |
| delay | gain | 0.0105 | 0.006905007375532389 | 34.238 | 0.00763243942184559 | 0.01240119213433634 |
| delay | weights | 2.35e-05 | 9.282119873053468e-06 | 60.502 | 1.1072734901251294e-05 | 2.7009015905487168e-05 |
| bank | field | 0.0515 | 0.025940967075738175 | 49.629 | 0.027342841598840335 | 0.08959169703013496 |
| bank | erased | 0.102 | 0.04813850497880619 | 52.805 | 0.0503242767246364 | 0.14852758310353686 |
| bank | gain | 0.0105 | 0.005127021587373522 | 51.171 | 0.006339168682429606 | 0.010928039396166263 |
| bank | weights | 2.75e-05 | 1.2960670919012207e-05 | 52.87 | 1.4603030008219592e-05 | 3.931146764481005e-05 |
| rebound | field | 0.0371 | 0.018373646101317347 | 50.475 | 0.018855622565570676 | 0.07617790302383948 |
| rebound | erased | 0.0685 | 0.029772810349299943 | 56.536 | 0.030118243568379298 | 0.11515028273129767 |
| rebound | gain | 0.0105 | 0.005061196789892398 | 51.798 | 0.005799654499843687 | 0.011784294070470018 |
| rebound | weights | 2.35e-05 | 1.2407708617122273e-05 | 47.201 | 1.308938757803219e-05 | 3.8192734832348124e-05 |
| base | field | 0.0371 | 0.018651416263862304 | 49.727 | 0.019493482362136043 | 0.08785656166902318 |
| base | erased | 0.0685 | 0.02997150600611591 | 56.246 | 0.03125269129299104 | 0.13870496553288073 |
| base | gain | 0.0105 | 0.004880016647453351 | 53.524 | 0.005844946475880091 | 0.006413498334510219 |
| base | weights | 2.35e-05 | 7.972183326638363e-06 | 66.076 | 7.996018489524195e-06 | 3.644278262173462e-05 |
| dense | field | 0.039 | 0.022206657584462938 | 43.06 | 0.02716068531102668 | 0.1332867709130877 |
| dense | erased | 0.07 | 0.035423000617042365 | 49.396 | 0.04430992635474666 | 0.20798122519326073 |
| dense | gain | 0.0105 | 0.006137341634289189 | 41.549 | 0.007243671637186367 | 0.012368070619476862 |
| dense | weights | 2.35e-05 | 1.187052325741104e-05 | 49.487 | 1.456937232554632e-05 | 5.7642940005744516e-05 |
| eye | field | 0.04 | 0.017130794389846434 | 57.173 | 0.017840087568719572 | 0.08366098602514173 |
| eye | erased | 0.074 | 0.027957245055288283 | 62.22 | 0.028844336071565033 | 0.13338374702896538 |
| eye | gain | 0.0102 | 0.0053160338749510365 | 47.882 | 0.005782983193686725 | 0.012107771270047665 |
| eye | weights | 2.4e-05 | 9.06681811373241e-06 | 62.222 | 9.539519962509335e-06 | 2.589596528424449e-05 |
| muscle | field | 0.04 | 0.016648340962054874 | 58.379 | 0.017487467375890145 | 0.10269076417298358 |
| muscle | erased | 0.074 | 0.027260170143680828 | 63.162 | 0.02863339810653023 | 0.16743081168001503 |
| muscle | gain | 0.0102 | 0.004833168873491237 | 52.616 | 0.005354362964808874 | 0.010993695566204862 |
| muscle | weights | 2.4e-05 | 7.128241100425019e-06 | 70.299 | 8.236559177339847e-06 | 4.297806810710218e-05 |
| both | field | 0.04 | 0.016639432774318574 | 58.401 | 0.017123163630673614 | 0.0685949408533833 |
| both | erased | 0.074 | 0.025418074080170928 | 65.651 | 0.02577743405870486 | 0.10319826362642438 |
| both | gain | 0.0102 | 0.005013948185306996 | 50.844 | 0.006017597430396597 | 0.010445551569353282 |
| both | weights | 2.4e-05 | 8.93924001559986e-06 | 62.753 | 9.439223180383817e-06 | 2.396532535607978e-05 |
| combined | field | 0.072 | 0.0307579767083535 | 57.281 | 0.03897574296728185 | 0.18431334319109993 |
| combined | erased | 0.136 | 0.05290942506692751 | 61.096 | 0.06639574968540311 | 0.30081943074313433 |
| combined | gain | 0.0091 | 0.0068640606571577474 | 24.571 | 0.008161774110089002 | 0.013751981564092103 |
| combined | weights | 3.7e-05 | 1.3729014102201066e-05 | 62.895 | 1.6127952195142277e-05 | 8.503770440283331e-05 |
| pooled | field | 0.0381 | 0.02060133110274113 | 45.928 | 0.023242394610966877 | 0.10894141756978971 |
| pooled | erased | 0.0655 | 0.03432817623112075 | 47.591 | 0.03879479141446707 | 0.1773872180033351 |
| pooled | gain | 0.0068 | 0.005243796599627127 | 22.885 | 0.00615660864728286 | 0.010785587578777987 |
| pooled | weights | 1.88e-05 | 1.022184424874299e-05 | 45.628 | 1.1506069997851079e-05 | 4.5582440729559413e-05 |

## Release blocker and reproduction

**Needs Role A repair.** The strong control passed all 77 checks, including all 51 confident windows. Its tightest constraint was pooled gain with 9.462% clearance. The oracle's tightest clearance was 22.885% on that same axis. The 600 s budget is 10.10 times the 59.42226 s Harbor verifier interval. Four times that interval is 237.68904 s. Oracle RSS had 43.16% clearance under 3 GiB.

The observed pooled gain would need a ceiling of at least 0.00616917247 to preserve 15% oracle clearance. That already admits the strong control at 0.00615660864728286. Tightening only that ceiling cannot solve this. On these subjects the dense transient field and erased scores and the combined field and erased scores show more separation. Validate changes across multiple independent draws before changing public limits. In particular, specify how quiet contacts and bank losses are selected relative to mode observability, and constrain the noise distribution within each stratum if discrimination depends on it. The frozen workload uses the best-conditioned of 60 random quiet subsets and splits lost banks equally between noise strata. Both are allowed by the public envelope. No tests or ceilings were changed after seeing these results.

Run from the benchmark root. The private directory named `weighted` is the strong control. The directory named `strong` is the byte-identical round 2 winner. The Harbor script replaces the two designated job directories.

```bash
id=bme-115-ieeejbhi-dbconformer-dual-branch-c
b=authoring/$id/b-controls/r3
sha256sum -c authoring/$id/b-freeze-current.sha256
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" weighted strong standalone-bypass static malformed
docker rmi -f bmebench-b-$id:verify
bash "$b/harbor.sh"
```

