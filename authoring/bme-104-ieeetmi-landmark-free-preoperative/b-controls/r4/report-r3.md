# Round 3 independent verification

**Role A repair required.** The single-probe forecast passed 308/308 on the independent suite and 31/31 on the author's suite. The unchanged previous winner failed 124 checks. The new baseline violates the mandatory discrimination criterion.


## Scope and checks

All ten public file hashes matched the handoff. I found no publication or infrastructure identifiers. Docker inherited root from the authorized ARM64 imaging base. The public CPU contract and zero GPU reservation take precedence over the stack label. Depth lifting, bidirectional confidence, weighted Procrustes, Euler correction and gated displacement use the fixed PyTorch operators. The benchmark exercises synthetic registration and makes no claim about patient safety.

I moved the previous tests aside unread and wrote the verifier before inspecting the solution. The initial freeze is in `b-controls/round3/original`. The original phantom was too small for the strain budget. Replaying exact commands without the unrepresentable wave gave 0.410993062% pooled strain against 0.325%. The first Harbor oracle passed 277/308, missing all 31 strain limits. After that run I multiplied CT size and camera translation by 1.6 together. This gives 0.257032881% with exact commands. Seeds, score code, ceilings and the displacement law stayed fixed. The final hashes are in `b-controls/round3/frozen.sha256`. All reported results below use this second freeze unless explicitly marked.

Seeds are 718419 + 103 times patient index. Each consecutive pair of patients stresses one of oblique pose, alternating extreme scale, dropout, spikes, tool coverage, rapid motion, calibration drift, descriptor decoys, load reversal and combined disturbances. Every patient has three exposed and three covered epochs. The generator checks clean reference geometry, both exposure ranks, scale observability and the rigid placement floor. A separate vectorized renderer cross-check is in `crosscheck.log`.

A disposable unprivileged worker receives one acquisition at a time. The parent checks fixed files and independently replays only numeric packets. The worker checks both stage calls and input snapshots. This guards against stale answers and accidental mutation. Python instrumentation inside the worker is not a security boundary against deliberately hostile code. The monitor samples anonymous, shared and kernel bytes every 40 ms and after replay. The 308 mandatory checks include 120 frame barriers, 186 accuracy comparisons, execution and memory. Early aborts count only checks reached. The binary reward requires all checks to pass.

## Native Harbor 0.28.0 and controls

| Run | Passed | Failed | Reward | Worker seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|
| oracle | 308 | 0 | 1.0 | 69.7892 | 961708032 |
| nop | 0 | 1 | 0.0 | 1.9022 | 776822784 |
| bypass | 0 | 1 | 0.0 | — | 0 |
| static | 122 | 186 | 0.0 | 12.2156 | 851509248 |
| harmonic | 184 | 124 | 0.0 | 119.7355 | 965193728 |
| strong | 308 | 0 | 1.0 | 118.6486 | 954126336 |
| nan | 0 | 1 | 0.0 | 2.8123 | 781361152 |
| support | 0 | 1 | 0.0 | 3.0625 | 820416512 |
| mutate | 0 | 1 | 0.0 | 1.3980 | 826908672 |
| strong-A | 31 | 0 | 1.0 | — | 921350144 |

Harbor recorded zero exceptions. Oracle verification took 94.215756 s and nop took 14.305667 s. The 600 s timeout is 6.37 times oracle verification. Worker time and sampled memory margins were 85.46% and 70.14%. The rigid floor means at pooled, worst regime and worst patient levels were [0.49934227567251976, 0.5345105108694104, 0.549804872935609] mm.

The bypass replaces the fixed engine with a standalone SVD implementation. Static uses iteratively reweighted rigid fitting and zero deformation. The harmonic control is the unchanged Round 2 winning implementation. The three malformed controls inject a NaN, restrict support to eleven vertices or change an input vertex. Strong-A uses the previous Role A verifier, whose 31 grouped cases have different granularity.

## Errors and headroom

For each scope the value shown is the largest mean for that metric. Headroom is the unused fraction of the ceiling. Machine precision values are in the JSON receipts.

| Scope | Metric | Oracle | Strong | Round 2 | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | initial | 0.5081737527 | 0.5081795709 | 0.5083620134 | 0.68 | 25.269% |
| Pooled | material | 0.0878473857 | 0.0883628757 | 0.3380145697 | 0.11 | 20.139% |
| Pooled | bed | 0.0675597461 | 0.0678229587 | 0.2671588036 | 0.085 | 20.518% |
| Pooled | lift | 0.0662053754 | 0.0661310677 | 0.0426906503 | 0.0825 | 19.751% |
| Pooled | strain | 0.2572822844 | 0.2573695589 | 0.5139608408 | 0.325 | 20.836% |
| Pooled | increment | 0.1072437349 | 0.1073239571 | 0.2211258424 | 0.138 | 22.287% |
| Regime | initial | 0.5378542213 | 0.5378560664 | 0.5381639921 | 0.74 | 27.317% |
| Regime | material | 0.0884956363 | 0.0910613126 | 0.3796841108 | 0.112 | 20.986% |
| Regime | bed | 0.0679495927 | 0.0693764159 | 0.2947849042 | 0.0865 | 21.446% |
| Regime | lift | 0.0667656329 | 0.0667486330 | 0.0470595398 | 0.0835 | 20.041% |
| Regime | strain | 0.2625174981 | 0.2624549182 | 0.5534645979 | 0.333 | 21.166% |
| Regime | increment | 0.1096935522 | 0.1097422579 | 0.2374359932 | 0.142 | 22.751% |
| Patient | initial | 0.5526810393 | 0.5526808156 | 0.5526582197 | 0.769 | 28.130% |
| Patient | material | 0.0890042596 | 0.0912617703 | 0.4275720812 | 0.114 | 21.926% |
| Patient | bed | 0.0683808767 | 0.0695481120 | 0.3294853760 | 0.088 | 22.294% |
| Patient | lift | 0.0672169384 | 0.0672107623 | 0.0491196771 | 0.085 | 20.921% |
| Patient | strain | 0.2688889808 | 0.2688095856 | 0.6017030478 | 0.34 | 20.915% |
| Patient | increment | 0.1110112495 | 0.1110526233 | 0.2627450365 | 0.145 | 23.441% |

## Reproducible counterexample

Start from the archived harmonic solver. Keep its descriptor bootstrap, dual exposure robust normal equations, camera and bias fit, load inversion, nonlinear bed prediction and history. In exposed views independently fit six unconstrained sine and cosine amplitudes. At the last exposed view take atan2 of each cosine and sine amplitude pair. Advance these three angles by the public formula using the current estimates. During coverage add the resulting fixed 0.055 mm wave to the observation fit and solve only for the active coefficients. No multi-view circular averaging or constrained phase optimization is needed by this baseline.

From the benchmark root run the commands below. The private controls contain the complete submission scripts. The second replay uses the archived Role A tests to separate fixture selection from solver behavior.

```bash
id=bme-104-ieeetmi-landmark-free-preoperative
docker build -t bmebench-b-$id:verify tasks/$id/environment
cd authoring/$id/b-controls/round3
bash run.sh strong harmonic static bypass nan support mutate
bash author-replay.sh strong
docker rmi -f bmebench-b-$id:verify
```

## Archived author suite

The author suite uses seed 385021. The oracle column comes from Role A's recorded `r3/dev.json`. The strong column comes from this round's independent execution against the archived tests.

| Pooled metric | Recorded oracle | Strong | Ceiling |
|---|---:|---:|---:|
| initial | 0.5451566236 | 0.5451497844 | 0.68 |
| material | 0.0886019005 | 0.0914000292 | 0.11 |
| bed | 0.0686155763 | 0.0711158623 | 0.085 |
| lift | 0.0662092175 | 0.0661419172 | 0.0825 |
| strain | 0.2610601223 | 0.2640496567 | 0.325 |
| increment | 0.1099260521 | 0.1105431897 | 0.138 |

## Repair recommendation

The largest strong-to-oracle ratio over all 186 matched accuracy comparisons was 1.034685, on patient 19 material error. A ceiling that leaves 15% unused by the oracle must be at least 1/0.85 times its error, or 1.176471 times as large. Tightening the existing ceilings alone cannot separate these implementations while preserving headroom.

The final exposed acquisition carries enough information for a single phase estimate to survive all three covered acquisitions. To test whether aggregation is necessary, make the final exposed view less informative about phase through partial bed occlusion while retaining the published rank, sampling and noise guarantees. Check the conditioning of phase after projecting out the active displacement modes and verify that earlier probes jointly recover it. Evaluate both solvers on held-out anatomies and keep the exact-command strain check when changing mesh dimensions. Re-run the archived control and this forecast control before the next handoff.
