# Round 3 Role A repair

## Decision

Ready for a new blind B review. The earlier C review used an older contract. This run keeps B's twelve scored families, six numerical tests, byte format, causal scan and coordinate conventions. It changes the delayed readout and both ceiling columns. No old Harbor receipt is counted as a current run.

## System and repair

The live path uses the upstream tokenizer, one positioned batch with absolute intervals, and the upstream span splitter. Restored positions and token IDs feed the concatenated embeddings in PositionBlock.forward. The frozen calibration then builds a numerical excitation and three decay modes for every token and lane. This is offline CPU compression of synthetic activations. PROVENANCE.md separates the paper's packing and positional operators from the benchmark's reduced scan, cache and storage design.

Previously, each lane had its own delayed accuracy target. The cache monitor now measures one normalized scalar per query. Each reader combines all twelve signed projections before squaring. The snapshot time remains sixteen tokens behind the weights. Errors from lane choices interact at every query, while switch, shared energy, moved readouts, handoff and maximum excursion still penalize distortion hidden by cancellation. The two cache MSE columns cannot be compared numerically with the old per-lane scores. The four other MSEs have identical definitions.

The new CPU reference uses six local 13-state beams of width 448, including pair-level downstream memory and the two actual tile counters. It propagates a quadratically relaxed future cost backward. At each snapshot it scores three extra discrete steps where available, then backs up to the snapshot. It removes duplicate signed projections and joins two tables of three-pair sums by residual buckets. Nonnegative local cost gaps bound this search. A fallback widens the candidate lists. Separate online prices budget the two clocks. The selected six trajectories become the next window's starting states. Every emitted decision is replayed continuously, including through row ends and partial tiles. This avoids carrying a single pruned Cartesian product across the family. The reference is a feasible heuristic without an optimality claim.

## Gates and independent checks

The development inputs are B's four groups of three independently scored families. They cover dense short rows, long rows, mixed bursts and low-complexity repeats at different densities. The calibration run used another draw. After freezing all 14 task files in r3/frozen.sha256, r3prepare.py generated a new stress seed and independent sequence seeds and calibration keys. It uses the same four group definitions and accepts draws using only the published length and density bounds. The selected keys are recorded in the stress logs. There was no selection by reward. This tests unseen inputs under the same generator, with separate blind testing still due from B.

The private grader derives coordinates independently, decodes the fixed storage, and replays the scan in float64. It checks frozen sources, input ownership, intermediate call arguments, changed batch outputs, perturbed calibration, exact integers, keys, intervening calls and boundary inputs. The probes now forward materialized iterables. r3scalar.py separately unpacked nibbles and offsets and replayed scalar states and cache queries at 16 lengths from 27 through 1024. All checks passed, including the first query cutoffs and tile boundaries. The single public smoke case passed.

## Oracle evidence

All four runs used the specified ARM64 Docker image, offline with two CPUs, four thread environment variables set to two, no GPU and a 4096 MiB container limit. The image runs as root. The RSS column uses the larger of self and child peaks. The time ratio uses the 600 s outer timeout. All 12 scored archive digests and float64 measurements repeated exactly within each suite.

| Run | Passed | Reward | Seconds | Timeout ratio | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| dev-1 | 34/34 | 1.0 | 57.64 | 10.41× | 695.49 |
| dev-2 | 34/34 | 1.0 | 49.05 | 12.23× | 696.02 |
| stress-1 | 34/34 | 1.0 | 44.66 | 13.44× | 696.34 |
| stress-2 | 34/34 | 1.0 | 38.38 | 15.63× | 696.84 |

Headroom is 100 × (1 − measured / limit). Each maximum is the largest value over all twelve families. Reward uses unrounded comparisons.

| Lock | Error | Limit | Dev | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|
| suite | switch | 0.00363 | 0.0029130272 | 19.75% | 0.0028516605 | 21.44% |
| suite | preview | 1.29e-13 | 1.0271989e-13 | 20.37% | 1.0371891e-13 | 19.60% |
| suite | full | 1.3e-13 | 1.0392808e-13 | 20.06% | 1.0283054e-13 | 20.90% |
| suite | shared | 0.0492 | 0.039302887 | 20.12% | 0.039085607 | 20.56% |
| suite | moved | 0.0608 | 0.048598075 | 20.07% | 0.048025695 | 21.01% |
| suite | handoff | 0.0499 | 0.039688343 | 20.46% | 0.039655334 | 20.53% |
| maximum | switch | 0.00433 | 0.003446904 | 20.39% | 0.0033776243 | 21.99% |
| maximum | preview | 1.33e-13 | 1.0565971e-13 | 20.56% | 1.0770566e-13 | 19.02% |
| maximum | full | 1.34e-13 | 1.0578944e-13 | 21.05% | 1.0548338e-13 | 21.28% |
| maximum | shared | 0.0547 | 0.044074982 | 19.42% | 0.044056032 | 19.46% |
| maximum | moved | 0.0635 | 0.05006223 | 21.16% | 0.051426542 | 19.01% |
| maximum | handoff | 0.0526 | 0.041275056 | 21.53% | 0.041129223 | 21.81% |
| peak | excursion | 1.56 | 1.2474569 | 20.03% | 1.2446853 | 20.21% |

Exact gates have no percentage allowance. Each lane uses 19 bytes per tile with 0–4 sorted refinements. Padding, reserved bits, integer inputs, disjoint calibration ranges, source hashes, interface and coordinate checks were exact. The worst excursion above covers scored families. The same 1.56 limit applies to every probe.

## Control results

All rows below come from the frozen Docker grader. Entries in the six numerical columns are unweighted suite means. The last column lists counts of families over each family ceiling in column order. A dash means no numerical archive was scored.

| Control | Reward | Checks | Seconds | Switch | Preview | Full | Shared | Moved | Handoff | Family misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| nop | 0.0 | 4/29 | 0.87 | – | – | – | – | – | – | – |
| r3_bypass | 0.0 | 32/34 | 37.82 | 0.002913027 | 1.027199e-13 | 1.039281e-13 | 0.03930289 | 0.04859807 | 0.03968834 | 0, 0, 0, 0, 0, 0 |
| r3_static | 0.0 | 10/34 | 2.20 | 0.3326169 | 0.9063632 | 0.5816759 | 25.36382 | 11.56464 | 2.662181 | 12, 12, 12, 12, 12, 12 |
| ctrl6e | 0.0 | 21/34 | 75.02 | 0.007777187 | 0.0001252281 | 0.0001130912 | 0.06810668 | 0.05716219 | 0.04408345 | 12, 12, 12, 12, 2, 0 |
| ctrl6g | 0.0 | 20/34 | 38.12 | 0.008584316 | 0.0001273388 | 0.0001289857 | 0.06966071 | 0.06496887 | 0.04466703 | 12, 12, 12, 12, 8, 0 |
| r3_alternating | 0.0 | 21/34 | 129.46 | 0.01405001 | 4.980111e-06 | 2.43101e-06 | 0.1156228 | 0.09822532 | 0.06741697 | 12, 12, 12, 12, 12, 12 |
| plain_join | 0.0 | 21/34 | 25.41 | 0.01105354 | 1.021953e-13 | 1.01846e-13 | 0.03991684 | 0.05678785 | 0.05409182 | 12, 0, 0, 0, 0, 7 |

* nop runs the untouched starter. r3_bypass serializes independently and uses the complete new compressor. Every scored archive digest matched the oracle. Upstream observation and pass-through checks rejected the bypass. r3_static uses the real packing and calibration with nearest integers and the four largest local refinement gains.
* ctrl6e uses B's original ctrl6d_plain.cpp at W=384, two alternating passes and weights (34, 4200, 2800, 0.85, 13, 2.5). All 48 unchanged per-family measurements exactly reproduce B's saved run. Both switch and shared now fail in every family even independently of the new cache definition.
* ctrl6g uses B's original ctrl6f_indep.cpp at W=384, one independent pass and shared weight 2.2. B did not preserve the full invocation here. The remaining weights use the documented ctrl6e settings. This rerun tests the identical solver class and does not reproduce all historical measurements. Separately, r3proof.py checks B's exact saved ctrl6g scores on the unchanged switch and shared definitions. Its original 0.00816134 and 0.06703960 means both fail, as do both metrics on all twelve individual families. The old cache values are excluded from this comparison.
* r3_alternating updates B's W=384 two-pass solver to charge each candidate against the current signed cache residual of the other eleven lanes. It uses exact pair readouts, raises the second-pass cache prices and increases switch, shared, moved and handoff weights. This is a full-contract alternating baseline.
* plain_join is a stronger ablation with W=384 joint pairs, the oracle's full cross-channel table join and online prices. It uses a fixed quadratic terminal penalty without a backward solve or discrete extension. It can meet both cache targets. Switch fails in 12 families. Handoff fails in seven across three groups. Both suite means fail. The primary strong controls above miss at least two limits in every family across all four groups.

## Reproduction

The task directory contains the public starter, solution and revised private regression grader. The authoring directory holds the controls, logs, prior snapshots and scripts. Build the environment with the prescribed dev tag. From this directory run r3batch.sh with dev-1 dev-2 stress-1 stress-2 and the control names above, then r3scalar.sh and python3 r3proof.py. The scripts reuse the saved stress seed. Only these named final run directories count. Pilot and trial directories used provisional thresholds. PUBLIC-HANDOFF.md hashes the ten public files. The full-tree scan covered all fourteen files and the license matches upstream. The independent B and C reports were retained as historical records.
