from confirm import *
a=root.parent
sections=[(root/'report.in').read_text(),(root/'seeds.md').read_text()]
table=['## Docker receipts','','| Run | Reward | Pass / 26 | Failed trains by protocol¹ | Failed means | Seconds | Cgroup peak bytes |','|---|---:|---:|---|---|---:|---:|']
for mode,(reward,n,groups,fail,seconds,peak) in stats.items():
    table.append(f"| {mode} | {reward:.1f} | {n} | {' / '.join(map(str,groups.values()))} | {', '.join(fail) or 'None'} | {seconds:.3f} | {peak:,} |")
runtime=max(stats[m][4] for m in oracles)
table+=['','¹ Staggered, periodic, late, bursts. A single scan may exceed several limits. The replay is the one passing check for each control.', '',f'The slowest oracle suite used {runtime:.3f} s, giving {600/runtime:.2f}× runtime headroom. Repeated runs have identical metrics and SHA-256 digests of every returned stack and trajectory.','',
'## Continuous headroom','','Reserve is 100 × (1 − observed / ceiling). Each protocol uses its worst train separately for each column. Values use full precision for decisions. The table shows percentages.','','| Statistic | Axis | Limit | Dev | Validation | Stress |','|---|---|---:|---:|---:|---:|']
values=[headroom('final/'+m) for m in oracles[::2]]
for g in limits:
    for i,k in enumerate(names):
        table.append(f'| {g} | {k} | {limits[g][i]:.5f} | ' + ' | '.join(f'{v[g][i]:.2f}' for v in values)+' |')
allr=[x for v in values for vals in v.values() for x in vals]
table+=['', '## Pooled errors','', '| Run | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
for m in oracles[::2]+modes:
    table.append(f'| {m} | '+' | '.join(f'{x:.8f}' for x in summary('final/'+m)['aggregate'])+' |')
(a/'A-REPORT.md').write_text('\n'.join(sections+table)+'\n')
status=json.loads((a/'round0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=len(modes),strong_baseline_failed_regimes=4,
              oracle_passes=len(oracles),oracle_trials=len(oracles),oracle_max_seconds=runtime,
              runtime_headroom=600/runtime,margin_percent=[min(allr),max(allr)],
              validation_seeds={g:list(map(int,x.split(','))) for g,x in seeds.items()},dev_seed=[131881,3347227629],controls={m:stats[m][0] for m in modes},
              pooled_axes=names,protocols=list(worst),evidence='r1/final/summary.json')
status['real_system_mechanisms']+=['four-echo water and fat interference with decay and off-resonance','synchronized train reconstruction and affine shot trajectories']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
