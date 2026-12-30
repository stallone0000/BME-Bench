# Role A verification report

## What is evaluated

The offline transmitter stores at most 164 signed coefficient/index pairs per 464-sample scalp segment. The same 4,100-bit payload must preserve the waveform, 13–50 Hz content and two contextual views offset by 375 ms. Sparse support decisions change overlapping frames and attention across every token. The physical metrics use the trace's ideal real-amplitude sparse projection error as the normalization. W measures excess error and H measures the band residual. R0 and R48 measure the two frozen client outputs in thousandths of a feature unit.

Both editable interfaces are inside the adapted upstream modules. The original frozen CNN, replicated windows, local transformer, bottleneck, global transformer and token projection execute on CUDA. The reference forms both receiver Jacobians, uses a regularized inverse Gram matrix and rank-one elimination with amplitude compensation, then applies batched BFGS on the nonlinear features and physical penalty before integer quantization. This is a benchmark extension of the paper’s channel representation and fast-band preservation problem. It makes no clinical performance claim.

The grader checks immutable source prefixes and weights, CUDA forward hooks during both calls, a differentiable two-view probe and packet constraints. Student code runs in a separate process. A fresh independent receiver built from the frozen portions checks the probe and re-encodes both decoded and original traces with the upstream channel extractor. The packet digest covers all int16 rows restored to generation order. Using a separate file without extending the upstream methods fails before scoring.

## Execution

Harbor 0.28.0 parsed the task configuration. The environment uses the authorized ARM64 base and includes the unmodified GPU compose template. Manual Docker runs requested GPUs with --gpus all. The actual checks used network-disabled, automatically removed GPU containers with two CPUs, two math threads and a 3 GiB memory cap. See run.sh and results/*.log. The public smoke passed with the installed solution. The two suites share the physical generator and differ in seed only. The unseen seed was drawn after calibration and is recorded for replay. No hidden trial was used to train the frozen encoder.

Development seed 17685. Independent seed 41946643628741.

| Run | Reward | Verify s | 600 s / verify | Cgroup peak MiB | CUDA reserved MiB | Max slots | Peak µV |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 42.55 | 14.1× | 1773.33 | 840.00 | 164 | 59.4312 |
| dev2 | 1.0 | 42.44 | 14.1× | 1754.08 | 840.00 | 164 | 59.4312 |
| unseen1 | 1.0 | 42.67 | 14.1× | 1790.33 | 840.00 | 164 | 55.0975 |
| unseen2 | 1.0 | 31.87 | 18.8× | 1772.61 | 840.00 | 164 | 55.0975 |

The packet capacity is a hard discrete limit with zero extra slots. All runs passed shape, gradient, finiteness, integration and ±100 µV guards. Cgroup and CUDA allocator peaks are separate observations on unified memory. Even their sum stays under 3 GiB. Paired runs match on every score and packet bit.

* dev SHA-256 `127fc21a95f9d2993b039163a3465252b29c9cb06ff09aaa13687d1a675ec801`
* unseen SHA-256 `5fb309094d83a3c851d05dfb0c4402f8cedbd2759e8c959875de4236ee2503d0`

## Oracle margins

Headroom is 100 × (cap − measured) / cap. Worst means the maximum of the 12 independently scored groups for each metric.

| Scope | Metric | Cap | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | W | 0.77 | 0.6277600 | 18.47% | 0.6301294 | 18.17% |
| pooled | H | 1.42 | 1.1539001 | 18.74% | 1.1543344 | 18.71% |
| pooled | R0 | 0.154 | 0.1252412 | 18.67% | 0.1250665 | 18.79% |
| pooled | R48 | 0.154 | 0.1231901 | 20.01% | 0.1228423 | 20.23% |
| worst | W | 1.0 | 0.8179417 | 18.21% | 0.8053672 | 19.46% |
| worst | H | 1.56 | 1.2663888 | 18.82% | 1.2602097 | 19.22% |
| worst | R0 | 0.184 | 0.1486102 | 19.23% | 0.1502806 | 18.33% |
| worst | R48 | 0.18 | 0.1447107 | 19.61% | 0.1496128 | 16.88% |

## Mechanical controls

All four required controls failed. Scores below use W / H / R0 / R48. The supplemental feature-priority variant is shown separately. Full-precision rows are in results.

| Control | Reward | Pooled | Per-axis group failures | Groups failing any |
|---|---:|---|---|---:|
| nop | 0.0 | Missing integrated receiver | — | — |
| standalone_bypass | 0.0 | Missing integrated receiver | — | — |
| decoupled_or_static | 0.0 | 0.1155132 / 0.8785503 / 22.6758717 / 22.4055157 | 0 / 0 / 12 / 12 | 12 |
| strong_competent_baseline | 0.0 | 0.8969026 / 1.3345249 / 0.1861484 / 0.1823321 | 3 / 1 / 4 / 4 | 4 |
| tuned | 0.0 | 0.9366402 / 1.3610514 / 0.1558414 / 0.1520405 | 3 / 1 / 3 / 2 | 4 |

The untouched starter and separate DCT transmitter fail on the receiver call. The integrated static control weights spectral energy and records features without using them for allocation. The strong control differentiates both client views, computes the exact diagonal of the Gauss–Newton metric including the DFT band term, and performs five progressive pruning stages with warm-started strong-Wolfe L-BFGS and per-row best retention. It uses a physical penalty of 0.36. The supplemental run (tuned.log, feature_priority.sh) uses 0.18. Earlier pilots with higher physical weights exposed insufficient discrimination under the first limits. The final reference carries compensated values into refinement and targets smaller feature errors. No model trial is implied by these numerical controls.

| Phantom | Dev oracle | Independent oracle | Strong control | Failed caps |
|---|---|---|---|---|
| Mu desynchronization | 0.5183470 / 1.1032840 / 0.1096673 / 0.1123618 | 0.5141011 / 1.0971326 / 0.1140379 / 0.1114106 | 0.7737266 / 1.2559005 / 0.1299985 / 0.1261004 | — |
| Beta rebound | 0.7221863 / 1.2002440 / 0.1411578 / 0.1421913 | 0.6923703 / 1.1878314 / 0.1319998 / 0.1279269 | 0.9648526 / 1.3806315 / 0.2209893 / 0.2018558 | R0 R48 |
| Task theta | 0.5331392 / 1.1033720 / 0.1128487 / 0.1142255 | 0.5224903 / 1.1016271 / 0.1178336 / 0.1127545 | 0.7663869 / 1.2515937 / 0.1515864 / 0.1530989 | — |
| Alpha blocking | 0.4952760 / 1.0934961 / 0.1015030 / 0.0988467 | 0.5245150 / 1.1023579 / 0.1161311 / 0.1111229 | 0.7408358 / 1.2375882 / 0.1310127 / 0.1302350 | — |
| Slow wave | 0.4964797 / 1.0844292 / 0.1197688 / 0.1164045 | 0.4998736 / 1.0834970 / 0.1128938 / 0.1085160 | 0.6755718 / 1.1978019 / 0.1194527 / 0.1187614 | — |
| Spindle burst | 0.6916790 / 1.1899171 / 0.1186392 / 0.1249668 | 0.6950247 / 1.1970056 / 0.1193341 / 0.1174343 | 0.9244901 / 1.3528131 / 0.1817059 / 0.1784915 | — |
| Blink | 0.5197752 / 1.1008355 / 0.1154648 / 0.1113579 | 0.5522392 / 1.1104475 / 0.1157561 / 0.1174679 | 0.7744850 / 1.2557774 / 0.1293157 / 0.1233861 | — |
| Muscle burst | 0.8179417 / 1.2663888 / 0.1486102 / 0.1447107 | 0.8053672 / 1.2602097 / 0.1502806 / 0.1496128 | 1.2165150 / 1.5659564 / 0.2411812 / 0.2381012 | W H R0 R48 |
| Contact transient | 0.5415815 / 1.1090048 / 0.1072903 / 0.1059044 | 0.5590301 / 1.1174791 / 0.1176964 / 0.1169366 | 0.8053774 / 1.2765333 / 0.1427402 / 0.1457470 | — |
| Evoked complex | 0.6001546 / 1.1376869 / 0.1248375 / 0.1200052 | 0.5979977 / 1.1340860 / 0.1235401 / 0.1144152 | 0.8495736 / 1.3024497 / 0.1514653 / 0.1647947 | — |
| Harmonic drive | 0.7698583 / 1.2360852 / 0.1427625 / 0.1404232 | 0.7845234 / 1.2456549 / 0.1415113 / 0.1414478 | 1.0773636 / 1.4583913 / 0.3182922 / 0.3103866 | W R0 R48 |
| Mixed activity | 0.7063524 / 1.2030134 / 0.1480558 / 0.1363962 | 0.7077127 / 1.1966036 / 0.1333804 / 0.1368272 | 1.0322285 / 1.4293682 / 0.2076844 / 0.1981750 | W R0 R48 |
