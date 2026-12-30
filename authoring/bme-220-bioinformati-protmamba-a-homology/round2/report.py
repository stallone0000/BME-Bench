"""Publish the private handoff only after checking complete measured results."""
from proof import *
check()
import sys
old=json.loads((d/'prior-reports/A-STATUS.json').read_text())
r={k:old[k] for k in ['task_id','subdomain','stack','gpu_required','repo_url','commit_sha']}
r.update(status='ready_for_b',round=2,
    real_system_mechanisms=[
     'Upstream positioned span relocation and token plus position embeddings',
     'Fixed preview, fixed full and switching live trajectories with selective state retention',
     'Paired recurrent readouts, relocated-residue overrides, and staggered two-horizon live context differences',
     'Continuous eight-token shared-port accounting across storage tiles and chains'],
    wrong_controls_failed=len(controls),
    strong_baseline_failed_regimes=len(failures(controls[1])),
    strong_baseline_failed_families=len(failures(controls[1])),
    strong_baseline_failed_groups=len({x['family'] for x in rows(controls[1]) if not x['passed']}),
    control_rewards={n:reward(n) for n in controls},
    control_failed_cases={n:failures(n) for n in controls},
    archived_reproduction_reward=reward('archived-check'),
    archived_reproduction_equal_measurements=72,
    oracle_rewards={n:reward(n) for n in names},
    oracle_verify_sec={n:elapsed(n) for n in names},
    min_runtime_factor=580/max(map(elapsed,names)),max_rss_kib=max(map(rss,names)),
    headroom_percent={n.split('-')[0]:{k:dict(zip(suite,[margins(n)[m][i] for m in suite])) for i,k in enumerate(['suite','maximum'])} | {'peak':margins(n)['excursion'][0]} for n in names[::2]},
    matching_repeated_archives=24, checks_per_run=42, private_evidence='round2/',proof='round2/proof.py',
    public_manifest='PUBLIC-HANDOFF.md', image_removed=True)
m=[v for n in names for group in margins(n).values() for v in group]
r.update(min_headroom_pct=min(m),max_headroom_pct=max(m))
out=['''# Role A · Evolution Round 2

## Scope and verdict

Ready for blind Role B review. The source is the solved __round-1 archive. Earlier reports numbered by internal repair attempt remain historical. The prior B report was reviewed in full. This round reuses its private development families and integration harness, with fresh grading logic for live replay, bandwidth and both cache channels. Independent blind cases remain for Role B.

PROVENANCE.md records the checkout and scope. The upstream tokenizer, positioned batch and span splitter still produce the packed family. Both embeddings enter the frozen CPU calibration. All four starter modules match the archived bytes. The switched replay and storage constraints are benchmark extensions on synthetic activations. No pretrained weights, biological prediction or external data are involved.

## Structural changes

* The two fixed readers share a stream with a third reader that toggles precision after checkpoint unions and uses full precision before moved targets. Its state survives the switch and drives the pair integrator, moved readout, checkpoint disagreement and handoff. Earlier innovations therefore affect later chains.
* A single clock event now tests two signed projections simultaneously. One reads a fixed state at lag 16. The other reads live context at lag 16 and, after two same-clock events, subtracts a scaled lag-48 state. Both errors are squared after pooling. A low error in the old scalar projection leaves the live difference uncontrolled.
* Each pair can issue at most two stored refinements during any eight consecutive tokens, including across tiles or chains. The per-lane limit of four per tile still applies. Compression is offline. The grader advances all three readers causally from the decoded bytes. The shared port, fixed storage, two CPUs and memory cap are the resource constraints.
* The grader checks six unweighted suite means and every individual family before rounding. The 12 input regimes are organized into four groups of three. Both the vocabulary and the only public smoke case remain unchanged. The contract states the archive rules, recurrence, clock warm-up, handoff weights, limits and binary decision.

## Reproduction of the solved strategy

The trial ended in XyD9B5J. Its artifact directory contained no workspace snapshot. The preserved implementation in a-controls/r1_winner/ comes from replaying the completed source edits. round2/recover.py verifies the 12 edit commands against the original rollout, the four final sizes against its file listing and the reconstructed files byte for byte against the control. The native optimizer uses a quadratic future cost, triangular search, scalar pair-list joins and profile retries. Only the install wrapper is new.

The original grader gave this recovered implementation 42/42 and 1.0. All 72 unrounded per-family measurements matched the original Harbor receipt. On the hardened grader it returned legal per-record byte encodings but exceeded the shared bandwidth limit and both delayed ceilings in all 12 regimes. Even ignoring the port, all six pooled numerical errors fail.

## Reference and tests

The native reference maintains six 19-component pair states and tracks the two most recent refinement events per pair alongside tile counts. It propagates relaxed quadratic costs backward, branches in a width-256 search, evaluates up to three further discrete tokens, and joins two tables of three-pair sums in two dimensions. It retains the previous snapshots for the older live subtraction. Prices adapt separately to each clock within each family. This is a feasible heuristic with no optimality guarantee.

round2/fit1 exposed a warm-up indexing disagreement at the second full query. The contract and scorer now begin differencing at the third query of each clock. The independent scalar decoder verified 20 lengths from 27 to 1024, both clock starts and warm-ups, switches, moved overrides, all six errors when defined, peak excursion and cross-tile issue expiry. The former N=64 probe serialized to 66 tokens and was corrected to 64. The internal early stop now matches the published 580 seconds.

Development and a separate calibration draw informed the limits. The 14 task files were hashed before generating validation.seed. The first draw satisfying public size and density constraints was accepted before encoding. Fresh strings, spans and calibration keys use the same strata, covering short chains, long and phase-aligned sequences, composition shifts, repeats and uneven relocation. The two runs of each suite matched exactly on all twelve archive hashes, measurements and peaks. The development and validation archive hash sets are disjoint.

## Docker evidence

All final runs used the local ARM64 compbio image with the prescribed task tag, offline networking, two CPUs, all four thread variables set to two, 4 GiB memory, automatic removal and a cleanup trap. The image was removed after verification. The verifier timer includes import and replay. The separate oracle install and public smoke run precede the timer. RSS is the larger of self and child peaks.

| Run | Reward | Checks passed | Failed scored cases | Seconds | Peak KiB |
|---|---:|---:|---:|---:|---:|''']
for n in ['archived-check',*names,*controls]:
    out.append(f"| {n} | {reward(n):.1f} | {sum(x['passed'] for x in data(n))}/42 | {len(failures(n))}/12 | {elapsed(n):.3f} | {rss(n)} |")
out.append(f"""
Worst reference time gives {r['min_runtime_factor']:.2f}× against 580 seconds. Measured margins range from {min(m):.2f}% to {max(m):.2f}%. Margin is 100 × (1 − measured / ceiling). Each maximum uses the largest of twelve individual measurements. The peak row uses the hard component limit.

| Axis | Suite cap | Dev mean | Margin | Fresh mean | Margin | Family cap | Dev max | Margin | Fresh max | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
x,y=names[::2]
for k in suite:
    row=[k]
    for j,l in enumerate([suite,worst]):
        row.append(f'{l[k]:.6g}')
        for n in (x,y):row.extend([f'{scores(n)[k][j]:.7g}',f'{margins(n)[k][j]:.2f}%'])
    out.append('| '+' | '.join(row)+' |')
out.append(f"| Peak | — | — | — | — | — | 1.56 | {peak(x):.6f} | {margins(x)['excursion'][0]:.2f}% | {peak(y):.6f} | {margins(y)['excursion'][0]:.2f}% |")
out.append("""
## Control discrimination

| Pooled error | Switch | Preview | Full | Shared | Moved | Handoff |
|---|---:|---:|---:|---:|---:|---:|""")
for n in controls[:-1]:
    out.append('| '+n+' | '+' | '.join(f'{scores(n)[k][0]:.7g}' for k in suite)+' |')
out.append(f"""
* strong_competent_baseline uses all three paths, both port constraints, width 384, two-step quadratic prediction with a terminal disagreement penalty, two extra discrete steps, adaptive prices and a two-dimensional join with 20 or 32 candidates per pair. It fails pooled switch error and {len(failures(controls[1]))} individual regimes across {r['strong_baseline_failed_groups']} groups. The individual failures are {', '.join(failures(controls[1]))}.
* two_step_mpc uses the same wider search and two-step quadratic cost horizon with zero terminal value. Its failures cover all four groups. These observations do not establish that all possible short-horizon methods fail.
* integer_only uses the reference search restricted to integer choices. Switching disagreement vanishes, but moved-target fidelity fails.
* decoupled_or_static uses actual upstream packing and calibration and selects refinements by local reconstruction gain subject to both bandwidth limits. Accumulated state fails.
* standalone_bypass independently serializes the rows before using the full reference compressor. Its twelve archive hashes match the reference. Hook and perturbation tests reject the missing upstream operations. nop leaves the starter unchanged.

## Evidence locations

The private round2/ directory holds per-run results.json, reward.txt and logs, generator seeds, the frozen manifest, build receipts and scalar checks. Run python3 round2/proof.py from the authoring directory to check the receipts, regression and margins. round2run.sh and round2scalar.sh reproduce the container calls after rebuilding the specified tag. PUBLIC-HANDOFF.md records the ten public file hashes. The anonymity scan also checked solution and tests. No private case generator, thresholds beyond the public contract, oracle source or provenance is copied into the workspace.""")
assert (d/'cleanup.log').exists() and 'tag absent' in (d/'cleanup.log').read_text()
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
(a/'A-STATUS.json').write_text(json.dumps(r,indent=2)+'\n')
