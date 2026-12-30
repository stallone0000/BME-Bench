from pathlib import Path
import json
from audit import a,r,t,costs,limits
data=json.loads((r/'proof.json').read_text())
prior=json.loads((r/'winner-proof.json').read_text())
assert prior['matched_archived_scored_batches']==12
seed=int((r/'fresh-offset').read_text())
w=data['r0_winner']
doc=[(r/'report-intro.md').read_text()]
add=doc.append
add('## Recovered winner and Docker controls\n')
add('The original Harbor trial was ksf8svT. The ten reviewed source-writing steps listed in r1/winner-proof.json reproduce both recorded sizes and compare byte for byte to the saved control. The archived Docker replay scored 1.0 on 28/28 checks. All twelve per-batch cost vectors, panel and lane counts, aggregate means and maxima matched the trial. The same two fragments were installed without edits for Round 1.\n')
add('| Submission | Reward | Checks passed | Scored regimes with measured cost failures | Verifier seconds |')
add('|---|---:|---:|---:|---:|')
for name,d in data.items():
    count=d['counts']
    fails=len(d['failed_regimes']) if 'failed_regimes' in d else '—'
    add(f"| {name} | {d['reward']} | {count['pass']}/{count['total']} | {fails} | {d['elapsed']:.3f} |")
add('\nMeasured regime values follow in contract order. An incomplete stream has no metric vector.\n')
add('| Control and regime | Storage | Writes | Reads | False | Retired peak |')
add('|---|---:|---:|---:|---:|---:|')
for name in ['r0_winner','strong_competent_baseline','decoupled_or_static']:
    for family,vals in data[name]['costs'].items():
        cells=[f'**{x:.5f}**' if x>float(limit) else f'{x:.5f}' for x,limit in zip(vals,limits[1])]
        add('| '+name+' / '+family+' | '+' | '.join(cells)+' |')
add('\nBold values exceed the regime ceiling. The recovered winner passed every exact check on the clade hierarchy stream. Its retired peak of 6.22672 bits per current incidence exceeded the 2.08 ceiling. That single violation suffices for a zero reward independently of all incomplete streams.')
if w['incomplete']:
    add('\nThe following winner streams did not finish the exact audit. They are excluded from the numerical comparison and no pooled vector is inferred.\n')
    for k,v in w['incomplete'].items(): add(f'* {k} — {v}')
add('''
The strong control uses the same subset retiling and joint panel optimization as the reference. It caches source zero and rebuilds the two revision layers in fixed source priority, reusing all identical images. This passes exactness and four cost axes but changes previously published assignments on overlap. It violates retired memory in all six regimes. The static control uses size-sorted, two-hash, per-bin panels and exact confirmation. The standalone control uses the complete live planner and an equivalent inline filter builder. It passes every numerical check and fails only the direct kernel requirement. The no-op leaves the starter untouched.

## Oracle headroom

The packaged development generator uses offset zero. The independently drawn validation offset was '''+str(seed)+''', selected after freezing the costs and solution. Each set was run twice. The thirty scored output digests matched on each repeat. r1/inputs.json contains input digests from the grammar and snapshot check. r1/audit.py reads the limits from CONTRACT.md and reconstructs both reductions from integer epoch charges. The table reports 100 × (1 − value / limit) in percent.\n''')
add('| Cost | Mean cap | Dev mean | Fresh mean | Regime cap | Dev max | Fresh max |')
add('|---|---:|---:|---:|---:|---:|---:|')
for j,k in enumerate(costs):
    row=[k]
    for i,lock in enumerate(['metrics_mean','metrics_max']):
        row.append(str(float(limits[i][j])))
        for run in ('dev','fresh'):
            row.append(f"{data[run][lock][j]:.6f} ({data[run][lock+'_margin'][j]:.2f}%)")
    add('| '+' | '.join(row)+' |')
oracles=[d for d in data.values() if d['reward']=='1.0']
vr=max(d['elapsed'] for d in oracles)
sr=max(d['max_stream_sec'] for d in oracles)
margins=[x for d in oracles for key in ['metrics_mean_margin','metrics_max_margin'] for x in d[key]]
add(f'''
Binding margins range from {min(margins):.3f}% to {max(margins):.3f}%. Across all individual regime comparisons the widest nonbinding gap was {max(d['individual_margin_range'][1] for d in oracles):.3f}% on development ragged read traffic. The slowest oracle verifier took {vr:.3f} seconds of 720 ({720/vr:.2f}×). The slowest scored stream including the audit took {sr:.3f} seconds of 100 ({100/sr:.2f}×).

The outer harness deadline was adjusted from 600 to 720 seconds to accommodate six sequential 100-second safety windows and compilation. This was a metadata and documentation change only. The Docker runner executes the same grader directly throughout. A rebuilt-image confirmation reproduced every development digest under the final metadata. Even at 600 seconds the minimum observed verifier headroom was {600/vr:.2f}×.

## Reproduction

Run in r1/. The launcher uses the prescribed image tag, two CPUs, the four thread limits, 4096 MiB memory, no network, automatic removal and an exit trap. All checks use the packaged tests except the explicit archive replay. The following commands are for an independent rerun. Keep the output directories separate when retaining original evidence.

```bash
./check-winner-source
./run build
./replay-original archive
python3 winner-check.py > winner-proof.json
python3 validate-inputs.py > inputs.json
for n in dev dev-repeat handoff-confirm; do ./run oracle "$n"; done
for n in fresh fresh-repeat; do ./run oracle "$n" "$(cat fresh-offset)"; done
for n in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do ./run "$n" "$n"; done
./audit.py
docker rmi -f bmebench-a-{a.name}:r1 || true
```

These are local Docker results. Independent Role B review remains pending.
''')
(a/'A-REPORT.md').write_text('\n'.join(doc))
status=json.loads((a/'A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=len(data['strong_competent_baseline']['failed_regimes']),strong_baseline_multi_axis_failed_regimes=0,oracle_rewards={n:float(d['reward']) for n,d in data.items() if d['reward']=='1.0'},validation_offset=seed,winner_round0_reward=1.0,winner_round1_reward=0.0,winner_measured_cost_failures=len(w['failed_regimes']),binding_headroom_pct=[min(margins),max(margins)],runtime_headroom=720/vr,stream_headroom=100/sr,evidence='r1/proof.json',control_rewards={n:float(d['reward']) for n,d in data.items() if d['reward']=='0.0'})
status['real_system_mechanisms']=status['real_system_mechanisms'][:4]+['Causal accession replacement and immutable panel retirement across two reader generations']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
