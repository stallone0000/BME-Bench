import json,hashlib
from pathlib import Path
from audit import r,a,t,costs,limits
proof=json.loads((r/'proof.json').read_text())
runs=list(proof)[:4]
controls=list(proof)[4:]
def failures(name):
    return [[k for v,u,k in zip(row,limits[1],costs) if v>float(u)] for row in proof[name]['costs'].values()]
def nfail(name,cut=1):
    return sum(len(l)>=cut for l in failures(name))
def margin(name):
    p=proof[name]
    return p['metrics_mean_margin']+p['metrics_max_margin']
margins=sum(map(margin,runs),[])
all_margins=margins+sum([proof[n]['individual_margin_range'] for n in runs],[])
rt=max(proof[n]['elapsed'] for n in runs)
st=max(proof[n]['max_stream_sec'] for n in runs)
offset=int((r/'fresh-offset').read_text())
status=json.loads((r/'previous/A-STATUS.json').read_text())
for k in ('winner_round0_reward','winner_round1_reward'):status.pop(k)
status.update(status="ready_for_b",round=2,validation_offset=offset,
              strong_baseline_failed_regimes=nfail('strong_competent_baseline'),
              strong_baseline_multi_axis_failed_regimes=nfail('strong_competent_baseline',2),
              oracle_rewards={n:float(proof[n]['reward']) for n in runs},
              winner_round1_reward=1.0,winner_round2_reward=0.0,
              winner_measured_cost_failures=nfail('r1_winner'),
              binding_headroom_pct=[min(margins),max(margins)],
              all_headroom_pct=[min(all_margins),max(all_margins)],
              runtime_headroom=720/rt,stream_headroom=100/st,
              evidence="r2/proof.json",control_rewards={n:float(proof[n]['reward']) for n in controls},
              task_manifest_sha256=hashlib.sha256((r/'task.sha256').read_bytes()).hexdigest())
status['real_system_mechanisms'][-1:]=['Causal partial accession releases over independent feed rosters',
   'Striped immutable panels, migration, per-channel uploads and three-epoch reader retention']
lines=[(r/'intro.md').read_text().rstrip(),'','## Frozen Docker results','',
       '| Submission | Reward | Checks passed | Regimes over a limit | Verifier seconds |',
       '|---|---:|---:|---:|---:|']
for n,p in proof.items():
    bad=nfail(n) if n!='nop' else '—'
    lines.append(f"| `{n}` | {p['reward']} | {p['counts']['pass']}/{p['counts']['total']} | {bad} | {p['elapsed']:.3f} |")
lines+=['','The strong control implements the same ownership reconciliation and support factoring as the oracle. It sizes sorted panels with an occupancy model and assigns the largest panels first to the least-loaded eligible channel within each cohort. This balances existing panels but cannot divide a large panel across channels. The static control builds one lane per bin and resizes every release. Before its run I replaced its legacy loss-blind expansion cache with the correct expansion shared by the oracle. The bypass independently constructs a filter and matches the oracle’s scored costs. Only the direct kernel check rejects it. The untouched starter fails exactness.','',
'Measured per-regime violations are listed below. Each of the three submissions completed all correctness checks.','',
'| Regime | Round 1 winner | Strong control | Static control |','|---|---|---|---|']
for i,f in enumerate(proof['dev']['costs']):
    lines.append('| '+f+' | '+' | '.join(', '.join(failures(n)[i]) or 'pass' for n in controls[:3])+' |')
lines+=['','| Control means | Storage | Writes | Read traffic | False dispatch | Quarantine | Transfer |','|---|---:|---:|---:|---:|---:|---:|']
for n in controls[:3]:
    lines.append('| '+n+' | '+' | '.join(f'{v:.6f}' for v in proof[n]['metrics_mean'])+' |')
lines+=['','## Headroom','',f'After freezing the task, I drew validation offset {offset}. Each pair of independent cold starts reproduced all 30 scored frame hashes on its own seed set. Both sets passed the complete suite. The table gives cost followed by headroom, computed as 100 × (1 − cost / ceiling). Limits are inclusive.','',
'| Axis | Lock | Ceiling | Development | Fresh |','|---|---|---:|---:|---:|']
for i,k in enumerate(costs):
    for j,lock in enumerate(['metrics_mean','metrics_max']):
        row=[k,['mean','worst regime'][j],str(float(limits[j][i]))]
        for n in ('dev','fresh'):
            row.append(f"{proof[n][lock][i]:.6f} ({proof[n][lock+'_margin'][i]:.2f}%)")
        lines.append('| '+' | '.join(row)+' |')
lines+=['',f"All pooled and individual regime margins fall between {min(all_margins):.2f}% and {max(all_margins):.2f}%. The slowest oracle verification took {rt:.3f} s against 720 s ({720/rt:.2f}×). The slowest oracle stream took {st:.3f} s against 100 s ({100/st:.2f}×). These timings include verifier work under shared host load.",'',
'## Evidence and handoff','',
'The Round 2 bundle is in tasks under this task ID. The public handoff contains the eleven public digests. The one framing smoke exposes no scored distributions. The hidden MIT notice matches the upstream license. Prior B and C reports describe Round 1. The new task still needs independent Role B review.','',
'Use `r2/run build` and `r2/final-run dev fresh dev-repeat fresh-repeat r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop` to reproduce the main receipts. The runner uses the required task-specific tag, automatic removal, two CPUs, four thread caps, no network and 4096 MiB. The final image build is in `r2/final-build.log`. Each run directory includes the verifier log, results JSON and reward. Earlier pilot logs predate the final ceilings. The task digest in `r2/initial-freeze.log` matches `r2/freeze.log`. The only interim change to the controls was the static cache correction. Run `python3 r2/audit.py` for the independent cross-check. The ledger test and archive replay have separate receipts. Cleanup is recorded in `r2/cleanup.log`.','']
(a/'A-REPORT.md').write_text('\n'.join(lines))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
