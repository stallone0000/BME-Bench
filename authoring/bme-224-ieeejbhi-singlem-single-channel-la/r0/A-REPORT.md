# Role A verification report

## What is evaluated

The offline transmitter stores at most 164 signed coefficient/index pairs per 464-sample scalp segment. The same 4,100-bit payload must preserve the waveform, 13–50 Hz content and two contextual views offset by 375 ms. Sparse support decisions change overlapping frames and attention across every token. The physical metrics use the trace's ideal real-amplitude sparse projection error as the normalization. W measures excess error and H measures the band residual. R0 and R48 measure the two frozen client outputs in thousandths of a feature unit.

Both editable interfaces are inside the adapted upstream modules. The original frozen CNN, replicated windows, local transformer, bottleneck, global transformer and token projection execute on CUDA. The reference forms both receiver Jacobians, uses a regularized inverse Gram matrix and rank-one elimination with amplitude compensation, then applies batched BFGS on the nonlinear features and physical penalty before integer quantization. This is a benchmark extension of the paper’s channel representation and fast-band preservation problem. It makes no clinical performance claim.

The first 322 lines of the shipped model differ from the pinned encoder only in a docstring. A strict checkpoint load and re-export in Docker reproduced the 3,271,729 float values in the anonymous state file exactly. See check-export.py and results/repair/export.log.

The private A grader checks immutable source prefixes and weights, CUDA forward hooks during both calls, a differentiable two-view probe and packet constraints. Student code runs in a separate process. A fresh independent receiver built from the frozen portions checks the probe and re-encodes both decoded and original traces with the upstream channel extractor. The packet digest covers all int16 rows restored to generation order. Using a separate file without extending the upstream methods fails before scoring.

## Repair and contract audit

The previous packetizer saturated each coefficient to int16 but could still reconstruct 100.498492 µV on a valid input. The final packetizer measures each quantized row with the stipulated float64 inverse DCT. It preserves legal rows byte for byte. For an excess peak p, it multiplies the codes by (100 − √164/256 − 10⁻⁹)/p and rounds once to nearest. Each active coefficient incurs at most 1/256 µV of rounding error. Orthonormal synthesis preserves the error vector's Euclidean norm, at most √164/256 µV. This bounds its largest absolute sample. Scaling cannot activate a zero slot or exceed the int16 range. The small additional allowance covers float64 numerical error.

The published contract and Role B tests remain byte-for-byte as supplied. The full offline input starts at n=0 on a 128 Hz clock. The clients have four 128-sample tokens each, beginning at 0/96/192/288 and 48/144/240/336. Their local five-token contexts replicate boundaries. Each view restarts positions and uses float32 0.01 scaling. No wrap, extra padding or causal prediction enters the calculation. The wire peak applies before feature scaling, including both endpoints. Quantization ties are free, denominator ties count with multiplicity, and equality passes all limits. The rectangular real FFT selects bins 48 through 181 inclusive.

## Execution

The environment uses the authorized ARM64 base and includes the unmodified GPU compose template. Manual Docker runs requested GPUs with --gpus all. The actual checks used network-disabled, automatically removed GPU containers with two CPUs, two math threads and a 3 GiB memory cap. See repair-run.sh and results/repair/. The public smoke passed with the installed solution. The Docker image used the required bmebench-a task tag. The two Role A suites share the physical generator and differ in seed only. The fresh seed was drawn after calibration and is recorded for replay. No hidden trial was used to train the frozen encoder.

Development seed 17685. Independent seed 18473301603125.

| Run | Reward | Verify s | 600 s / verify | Cgroup peak MiB | CUDA reserved MiB | Max slots | Peak µV |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 34.02 | 17.6× | 1772.55 | 840.00 | 164 | 59.4312 |
| dev2 | 1.0 | 37.36 | 16.1× | 1768.67 | 840.00 | 164 | 59.4312 |
| fresh1 | 1.0 | 52.69 | 11.4× | 1757.82 | 840.00 | 164 | 57.1184 |
| fresh2 | 1.0 | 50.09 | 12.0× | 1781.73 | 840.00 | 164 | 57.1184 |

The packet capacity is a hard discrete limit with zero extra slots. All runs passed shape, gradient, finiteness, integration and ±100 µV guards. Cgroup and CUDA allocator peaks are separate observations on unified memory. Even their sum stays under 3 GiB. Paired runs match on every score and packet bit.

* dev SHA-256 `127fc21a95f9d2993b039163a3465252b29c9cb06ff09aaa13687d1a675ec801`
* fresh SHA-256 `e82d0cae8273db0785866455ec866082ec0baee1a557c9bece747f200d33a1e1`

## Oracle margins

Headroom is 100 × (cap − measured) / cap. Worst means the maximum of the 12 independently scored groups for each metric.

| Scope | Metric | Cap | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | W | 0.77 | 0.6277600 | 18.47% | 0.6279391 | 18.45% |
| pooled | H | 1.42 | 1.1539001 | 18.74% | 1.1537391 | 18.75% |
| pooled | R0 | 0.154 | 0.1252412 | 18.67% | 0.1227224 | 20.31% |
| pooled | R48 | 0.154 | 0.1231901 | 20.01% | 0.1229816 | 20.14% |
| worst | W | 1.0 | 0.8179417 | 18.21% | 0.8130303 | 18.70% |
| worst | H | 1.56 | 1.2663888 | 18.82% | 1.2631844 | 19.03% |
| worst | R0 | 0.184 | 0.1486102 | 19.23% | 0.1428247 | 22.38% |
| worst | R48 | 0.18 | 0.1447107 | 19.61% | 0.1483402 | 17.59% |

## Independent verifier replay

The existing Role B entry point ran directly in Docker with the repaired solution. All 33 checks passed, including all 12 groups and the pooled SLA. Reward was 1.0. The verifier took 84.387 s (7.11× timeout margin). The edge batch peaked at 99.949711741 µV with at most 164 slots. The quality batch peaked at 90.976938 µV with at most 164 slots.

The 192-row call took 24.970 s. Hooks counted 58944 receiver input rows, 117888 CUDA views, 307 CNN and 307 global Transformer calls. Maximum absolute forward error was 0 and VJP error was 1.86e-09. Peak RSS was 2258.04 MiB out of 3072 and peak reserved GPU memory was 840.00 MiB out of 2048.

| Role B axis | Pooled | Margin | Maximum group | Margin |
|---|---:|---:|---:|---:|
| W | 0.559551 | 27.33% | 0.659476 | 34.05% |
| H | 1.122258 | 20.97% | 1.170653 | 24.96% |
| R0 | 0.113311 | 26.42% | 0.131199 | 28.70% |
| R48 | 0.113406 | 26.36% | 0.132316 | 26.49% |

Role B uses an independently designed clinical generator. Its W and both feature margins exceed the 24% calibration target on the pooled batch. The quality scores agree with the pre-repair report to its displayed precision. The 15–24% calibration check above uses the Role A development and newly drawn suites. The public thresholds, independent fixtures and quality optimizer are unchanged.

## Additional peak regression

The private stress/boundary.py run paired 192 traces with and without the final safeguard, including 144 traces reaching exactly 100 µV in magnitude and 48 polarity inversions among those 144. It corrected 29 rows. The other 163 packets were bit-identical. The largest absolute decoded sample fell from 114.104401575 to 99.951931986 µV. No correction introduced a new slot. The maximum count was 164. This is a wire regression separate from the scored quality suites.


## Mechanical controls

All four required controls and the supplemental variant failed on the development suite. Scores below use W / H / R0 / R48. The supplemental feature-priority variant is shown separately. Full-precision rows are in results/repair/.

| Control | Reward | Pooled | Per-axis group failures | Groups failing any |
|---|---:|---|---|---:|
| nop | 0.0 | Missing integrated receiver | — | — |
| standalone_bypass | 0.0 | Missing integrated receiver | — | — |
| decoupled_or_static | 0.0 | 0.1155132 / 0.8785503 / 22.6758717 / 22.4055157 | 0 / 0 / 12 / 12 | 12 |
| strong_competent_baseline | 0.0 | 0.8969026 / 1.3345249 / 0.1861484 / 0.1823321 | 3 / 1 / 4 / 4 | 4 |
| feature_priority | 0.0 | 0.9366402 / 1.3610514 / 0.1558414 / 0.1520405 | 3 / 1 / 3 / 2 | 4 |

The untouched starter and separate DCT transmitter fail on the receiver call. The integrated static control weights spectral energy and evaluates the receiver without using its features for allocation. The strong control differentiates both client views, computes the exact diagonal of the Gauss–Newton metric including the DFT band term, and performs five progressive pruning stages with warm-started strong-Wolfe L-BFGS and per-row best retention. It uses a physical penalty of 0.36. The supplemental run (feature_priority.log, feature_priority.sh) uses 0.18. All three integrated controls saturate the wire codes and enforce the decoded peak before scoring. The strong control missed both feature ceilings for beta rebound, muscle burst, harmonic drive and mixed activity. All four quality ceilings failed for muscle burst. The score reflects numerical quality after a valid decode. These tests do not measure frontier-agent performance.

| Phantom | Dev oracle | Independent oracle | Strong control | Failed caps |
|---|---|---|---|---|
| Mu desynchronization | 0.5183470 / 1.1032840 / 0.1096673 / 0.1123618 | 0.5077534 / 1.0912224 / 0.1118093 / 0.1096723 | 0.7737266 / 1.2559005 / 0.1299985 / 0.1261004 | — |
| Beta rebound | 0.7221863 / 1.2002440 / 0.1411578 / 0.1421913 | 0.6825140 / 1.1794666 / 0.1321246 / 0.1313182 | 0.9648526 / 1.3806315 / 0.2209893 / 0.2018558 | R0 R48 |
| Task theta | 0.5331392 / 1.1033720 / 0.1128487 / 0.1142255 | 0.5092263 / 1.0980768 / 0.1135512 / 0.1147680 | 0.7663869 / 1.2515937 / 0.1515864 / 0.1530989 | — |
| Alpha blocking | 0.4952760 / 1.0934961 / 0.1015030 / 0.0988467 | 0.5087037 / 1.0951378 / 0.1029107 / 0.1059287 | 0.7408358 / 1.2375882 / 0.1310127 / 0.1302350 | — |
| Slow wave | 0.4964797 / 1.0844292 / 0.1197688 / 0.1164045 | 0.4630473 / 1.0712810 / 0.1138616 / 0.1109888 | 0.6755718 / 1.1978019 / 0.1194527 / 0.1187614 | — |
| Spindle burst | 0.6916790 / 1.1899171 / 0.1186392 / 0.1249668 | 0.6974934 / 1.1972343 / 0.1252969 / 0.1252667 | 0.9244901 / 1.3528131 / 0.1817059 / 0.1784915 | — |
| Blink | 0.5197752 / 1.1008355 / 0.1154648 / 0.1113579 | 0.5159889 / 1.0935331 / 0.1160542 / 0.1169150 | 0.7744850 / 1.2557774 / 0.1293157 / 0.1233861 | — |
| Muscle burst | 0.8179417 / 1.2663888 / 0.1486102 / 0.1447107 | 0.8130303 / 1.2631844 / 0.1428247 / 0.1483402 | 1.2165150 / 1.5659564 / 0.2411812 / 0.2381012 | W H R0 R48 |
| Contact transient | 0.5415815 / 1.1090048 / 0.1072903 / 0.1059044 | 0.5820052 / 1.1312416 / 0.1118753 / 0.1186216 | 0.8053774 / 1.2765333 / 0.1427402 / 0.1457470 | — |
| Evoked complex | 0.6001546 / 1.1376869 / 0.1248375 / 0.1200052 | 0.6103044 / 1.1463941 / 0.1184498 / 0.1104580 | 0.8495736 / 1.3024497 / 0.1514653 / 0.1647947 | — |
| Harmonic drive | 0.7698583 / 1.2360852 / 0.1427625 / 0.1404232 | 0.8042228 / 1.2529621 / 0.1413963 / 0.1417718 | 1.0773636 / 1.4583913 / 0.3182922 / 0.3103866 | W R0 R48 |
| Mixed activity | 0.7063524 / 1.2030134 / 0.1480558 / 0.1363962 | 0.7097970 / 1.2041825 / 0.1349666 / 0.1333164 | 1.0322285 / 1.4293682 / 0.2076844 / 0.1981750 | W R0 R48 |
