# Independent paired alignment review

**needs_a_repair**. The submitted oracle passes the public thresholds but pooled J leaves only 2.049% headroom. The 15% review margin requires J ≤ 0.14535. This is the only release blocker. No public files, thresholds or solution files were changed.

## Public audit and independent implementation

All 17 public SHA-256 hashes matched. No prohibited citation, identifier, host, path or mirror appeared. The institutional MIT notice remains. The authorized ARM64 image inherits root. The driver uses actual batched BWT seeding, sampled suffix recovery, two orientations and upstream insert scoring. This task explicitly specifies CPU execution and zero GPUs. The public contract defines ties, work accounting, state sharing and normalization. I moved prior grading material into prior-B.RSbsDt, built from public files and recorded b-controls/freeze.sha256 before opening solution or prior controls. The final hashes match.

The executable test.sh rebuilds from fresh source, checks all fixed units and both prefixes, links the frozen driver with an index and path guard, and runs each regime in a fresh unprivileged process with only the static mapper in its root. Address space is capped at 1 GiB and output at 32 MiB. Manual controls also ran with 3 GiB total memory, two CPUs and networking disabled. The native oracle cgroup peak observed during verification was 234606592 bytes. Source checks and isolation deter ordinary bypasses. They do not prove arbitrary submitted C++ is free of side effects.

The separate scorer reconstructs eligibility using the original index. A forward recurrence sums all paths ending in M, with either adjacency or one complete gap of up to 16 bases between matches. Direct path evaluation checks endpoints, band, consumption, alphabet, adjacency and unique triples. Products use the same state across both ends. TV is summed as positive excess on the exported support, equivalent to half the full L1 distance. Private unit.cpp exhaustively enumerated a short two-state example within 1e-12 relative error and tested malformed paths. No undocumented malformed input or subgroup threshold is imposed.

## Native Harbor 0.28.0

| Agent | Trial | Reward | Passed | Failed | Exceptions | Verifier s |
|---|---|---:|---:|---:|---:|---:|
| oracle | bme-133-bioinformati-fast-genomi__oDtNNDL | 1.0 | 25 | 0 | 0 | 41.419416 |
| nop | bme-133-bioinformati-fast-genomi__aRf3y38 | 0.0 | 1 | 12 | 0 | 14.705175 |

The 600 s timeout provides 14.49× the oracle verification time. There are 25 checks on complete output. Invalid regimes prevent aggregation, and invalid sources prevent execution.

## Wrong controls

| Control | Reward | Passed | Failed | Failed checks |
|---|---:|---:|---:|---|
| nop | 0.0 | 1 | 12 | short, converted, insert-tail, missing, long, repeats, mixed, reversed, twins, noisy, band-edge, state-shift |
| standalone-bypass | 0.0 | 0 | 1 | source/build |
| naive | 0.0 | 17 | 8 | pooled-J, pooled-M, pooled-T, pooled-V, worst-J, worst-M, worst-T, worst-V |
| strong-competent-baseline | 0.0 | 19 | 6 | pooled-J, pooled-T, pooled-V, worst-J, worst-T, worst-V |
| archived-mass | 0.0 | 19 | 6 | pooled-M, pooled-T, pooled-V, worst-M, worst-T, worst-V |
| greedy | 0.0 | 18 | 7 | pooled-J, pooled-M, pooled-T, pooled-V, worst-M, worst-T, worst-V |
| adaptive | 0.0 | 23 | 2 | pooled-T, worst-T |

The standalone executable replaces the driver. The naive policy picks a central gap at the first hit. The new strong policy uses the archived independent two-state forward and best-first path search, rescoring up to 24 paths per state and pruning to 128 high-mass pairs. It greedily evaluates all six normalized costs after each possible addition and returns the best prefix through 64. Its myopic choices lose joint support and distort both projections. Archived winners include the 93% mass or 18-pick rule, fixed nine-pair/eight-row greedy rule and original adaptive price policy. All failed.

## Measured costs and repair experiment

Headroom is 100 × (1 − cost / ceiling). The last two columns use a private Docker replay changing the oracle pair coefficient from 0.019 to 0.015. All other terms and the verifier stay fixed.

| Axis | Ceiling | Native oracle | Margin | Strong | Replay | Replay margin |
|---|---:|---:|---:|---:|---:|---:|
| pooled-J | 0.171 | 0.16749558631229464 | 2.049% | 0.341011568214692 | 0.13271979013306393 | 22.386% |
| pooled-M | 0.0496 | 0.024888381536946055 | 49.822% | 0.029188010733616567 | 0.020684334789619174 | 58.298% |
| pooled-A | 19 | 11.613628472222222 | 38.876% | 11.423958333333333 | 13.768923611111111 | 27.532% |
| pooled-U | 14.5 | 11.486979166666666 | 20.779% | 11.725694444444445 | 11.727517361111111 | 19.121% |
| pooled-T | 0.00157 | 0.00021418068241720446 | 86.358% | 0.003929776609118135 | 0.00019103286216405784 | 87.832% |
| pooled-V | 0.0598 | 0.031118298783402002 | 47.963% | 0.1441350958125465 | 0.02607734947708824 | 56.392% |
| worst-J | 0.365 | 0.30008848965662155 | 17.784% | 0.42824954343453864 | 0.25800750590485894 | 29.313% |
| worst-M | 0.102 | 0.045617669211496945 | 55.277% | 0.054588999059742085 | 0.04259947854594278 | 58.236% |
| worst-A | 21.5 | 12.591666666666667 | 41.434% | 15.323958333333334 | 15.109375 | 29.724% |
| worst-U | 19.4 | 13.6875 | 29.446% | 14.389583333333333 | 14.275 | 26.418% |
| worst-T | 0.00224 | 0.00038787090746043504 | 82.684% | 0.005716354374527675 | 0.0003489935293593674 | 84.420% |
| worst-V | 0.108 | 0.055527416441351236 | 48.586% | 0.21147817887849218 | 0.04755990091490459 | 55.963% |

## Workload and counterexample

Each row covers 40 shuffled panels of 24 pairs with seed 908172 + 119 × zero-based regime number. Every regime has 600 pairs with both lengths changed and 504 with both lengths off by one. The generator uses 12–18 repeat-gap panels with a run-boundary homolog. A separate scan found 9–24 panels with duplicate oriented windows. Cases include low-quality mismatches, whole missing ends, highly asymmetric conversion, 5-sigma inserts, 144-base windows and ±8 indels. The pooled J counterexample is the mean of the following equally weighted regime values.

| Regime | Oracle J | Strong J | Replay J |
|---|---:|---:|---:|
| short | 0.11026733863355408 | 0.2920890617865618 | 0.09251752499149754 |
| converted | 0.16516785281143476 | 0.35263491980171685 | 0.11812825451427268 |
| insert-tail | 0.12701121578683328 | 0.3272567954633171 | 0.091832975340844 |
| missing | 0.14120834649820477 | 0.2956621414021412 | 0.11270788275686398 |
| long | 0.1289047133173795 | 0.2810532983536769 | 0.09407146072150062 |
| repeats | 0.30008848965662155 | 0.41518719105676566 | 0.25800750590485894 |
| mixed | 0.24584900275380578 | 0.377274531493232 | 0.19881864451054487 |
| reversed | 0.12431476773168121 | 0.31006929378034204 | 0.08450572357667463 |
| twins | 0.17815817007043583 | 0.36654856118266826 | 0.14171690341235282 |
| noisy | 0.12627029831632544 | 0.2928056875521077 | 0.09686372144602853 |
| band-edge | 0.1822879153652821 | 0.35330779326923556 | 0.15445884067369553 |
| state-shift | 0.18041892480597704 | 0.42824954343453864 | 0.149008043747633 |

## Reproduction

Run from the repository root. The native script replaces the two named job directories. The manual scripts use ephemeral containers and write evidence under b-controls.

```bash
id=bme-133-bioinformati-fast-genomic-read-ali
b=authoring/$id/b-controls
python3 -B "$b/check.py"
bash "$b/native.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for c in standalone-bypass naive strong-competent-baseline archived-mass greedy adaptive; do
  bash "$b/run.sh" "$c"
done
bash "$b/moderate.sh"
bash "$b/price.sh"
docker rmi -f bmebench-b-$id:verify || true
```

The more aggressive 0.011 coefficient in price.sh reduced pooled J to 0.09868915251213534 but raised worst A to 20.1 against 21.5. Prefer the moderate change and revalidate on Role A's separate suites before promotion.

