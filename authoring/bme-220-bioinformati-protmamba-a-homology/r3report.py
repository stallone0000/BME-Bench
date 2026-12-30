from r3proof import *

check()
seed=load(A/'seed_spec.json')
report=[]
add=report.append
add("""# Round 3 Role A repair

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
|---|---:|---:|---:|---:|---:|""")
for c in runs:
    d=result(c)
    add(f"| {c} | 34/34 | 1.0 | {d['elapsed_sec']:.2f} | {600/d['elapsed_sec']:.2f}× | {case(d,'peak_rss_limit')['metrics']['peak_rss_kib']/1024:.2f} |")
add("""
Headroom is 100 × (1 − measured / limit). Each maximum is the largest value over all twelve families. Reward uses unrounded comparisons.

| Lock | Error | Limit | Dev | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|""")
summaries=[summary(result(c)) for c in ['dev-1','stress-1']]
for level in ['suite','maximum','peak']:
    for k in (L[level] if level!='peak' else ['excursion']):
        def get(obj):return obj[level][k] if level!='peak' else obj[level]
        add(f'| {level} | {k} | {get(L):.6g} | '+ ' | '.join(f'{get(s):.8g} | {get(margins(s)):.2f}%' for s in summaries)+' |')
add("""
Exact gates have no percentage allowance. Each lane uses 19 bytes per tile with 0–4 sorted refinements. Padding, reserved bits, integer inputs, disjoint calibration ranges, source hashes, interface and coordinate checks were exact. The worst excursion above covers scored families. The same 1.56 limit applies to every probe.

## Control results

All rows below come from the frozen Docker grader. Entries in the six numerical columns are unweighted suite means. The last column lists counts of families over each family ceiling in column order. A dash means no numerical archive was scored.

| Control | Reward | Checks | Seconds | Switch | Preview | Full | Shared | Moved | Handoff | Family misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|""")
for c in controls:
    d=result(c)
    v=summary(d)
    nums=' | '.join(f'{x:.7g}' for x in v['suite'].values()) if v else ' | '.join(['–']*6)
    misses=', '.join(str(len(x)) for x in failures(d).values()) if v else '–'
    add(f"| {c} | 0.0 | {d['counts']['pass']}/{d['counts']['total']} | {d['elapsed_sec']:.2f} | {nums} | {misses} |")
add("""
* nop runs the untouched starter. r3_bypass serializes independently and uses the complete new compressor. Every scored archive digest matched the oracle. Upstream observation and pass-through checks rejected the bypass. r3_static uses the real packing and calibration with nearest integers and the four largest local refinement gains.
* ctrl6e uses B's original ctrl6d_plain.cpp at W=384, two alternating passes and weights (34, 4200, 2800, 0.85, 13, 2.5). All 48 unchanged per-family measurements exactly reproduce B's saved run. Both switch and shared now fail in every family even independently of the new cache definition.
* ctrl6g uses B's original ctrl6f_indep.cpp at W=384, one independent pass and shared weight 2.2. B did not preserve the full invocation here. The remaining weights use the documented ctrl6e settings. This rerun tests the identical solver class and does not reproduce all historical measurements. Separately, r3proof.py checks B's exact saved ctrl6g scores on the unchanged switch and shared definitions. Its original 0.00816134 and 0.06703960 means both fail, as do both metrics on all twelve individual families. The old cache values are excluded from this comparison.
* r3_alternating updates B's W=384 two-pass solver to charge each candidate against the current signed cache residual of the other eleven lanes. It uses exact pair readouts, raises the second-pass cache prices and increases switch, shared, moved and handoff weights. This is a full-contract alternating baseline.
* plain_join is a stronger ablation with W=384 joint pairs, the oracle's full cross-channel table join and online prices. It uses a fixed quadratic terminal penalty without a backward solve or discrete extension. It can meet both cache targets. Switch fails in 12 families. Handoff fails in seven across three groups. Both suite means fail. The primary strong controls above miss at least two limits in every family across all four groups.

## Reproduction

The task directory contains the public starter, solution and revised private regression grader. The authoring directory holds the controls, logs, prior snapshots and scripts. Build the environment with the prescribed dev tag. From this directory run r3batch.sh with dev-1 dev-2 stress-1 stress-2 and the control names above, then r3scalar.sh and python3 r3proof.py. The scripts reuse the saved stress seed. Only these named final run directories count. Pilot and trial directories used provisional thresholds. PUBLIC-HANDOFF.md hashes the ten public files. The full-tree scan covered all fourteen files and the license matches upstream. The independent B and C reports were retained as historical records.
""")
(A/'A-REPORT.md').write_text('\n'.join(report))
status=dict(status='ready_for_b',task_id=A.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],round=3,
real_system_mechanisms=['Upstream unaligned row packing, span relocation and position restoration','Token and row-local position embeddings','Two-precision causal activation replay and pair integration','Pooled delayed cache queries, checkpoint switches and chain handoffs'],
wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,strong_baseline_failed_families=12,control_rewards={c:result(c)['reward'] for c in controls},
oracle_rewards={c:result(c)['reward'] for c in runs},oracle_verify_sec={c:result(c)['elapsed_sec'] for c in runs},
headroom_percent={k:margins(s) for k,s in zip(['dev','stress'],summaries)},archive_repeatability=True,anonymity_clean=True)
(A/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
