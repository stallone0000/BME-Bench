from pathlib import Path
import json, math, os
root = Path(__file__).resolve().parent
os.chdir(root)
d=Path('runs/r1/verified')
cases=['dev1','dev2','fresh1','fresh2','dev_timing','r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','uniform_exposure']
records={k:json.loads((d/(k+'.json')).read_text()) for k in cases}
dev=records['dev1']
table=['| Scope | Axis | Ceiling | Development | Margin | Fresh | Margin |',
       '|---|---|---:|---:|---:|---:|---:|']
margins={}
for scope in ['pooled','regime']:
    for k,limit in dev[scope+'_limits'].items():
        row=['Pooled' if scope=='pooled' else 'Worst',k,str(limit)]
        for label in ['dev','fresh']:
            rec=records[label+'1']
            means=[v[k] for v in rec['regime_metrics'].values()]
            v=sum(means)/6 if scope=='pooled' else max(means)
            if scope=='pooled':
                assert math.isclose(v,rec['pooled_metrics'][k],abs_tol=1.e-12)
            m=100*(1-v/limit)
            margins.setdefault(label+'_'+scope,{})[k]=round(m,4)
            row.extend([f'{v:.7f}',f'{m:.2f}%'])
        table.append('| '+' | '.join(row)+' |')
print(*table,sep='\n')
for label in ['dev','fresh']:
    first,second=records[label+'1'],records[label+'2']
    assert first['regime_metrics']==second['regime_metrics'] and first['pooled_metrics']==second['pooled_metrics']
    assert len(first['regime_metrics'])==6
assert records['dev1']['regime_metrics']!=records['fresh1']['regime_metrics']
matrix=['| Run | Reward | Seconds | Checks passed | Regimes measured | Measured failures |',
        '|---|---:|---:|---:|---:|---:|']
def losses(r):
    return sum(any(m[k]>lim for k,lim in r['regime_limits'].items()) for m in r['regime_metrics'].values())
for i,(name,r) in enumerate(records.items()):
    assert r['pooled_limits']==dev['pooled_limits'] and r['regime_limits']==dev['regime_limits']
    assert r['reward']==float(i<5) and 'F00_harness' not in r['families']
    if i<5:
        assert r['counts']['fail']==0 and r['elapsed_sec']*4 <= 600
        assert records['dev1' if name.startswith('dev') else 'fresh1']['regime_metrics']==r['regime_metrics']
    if name=='r0_winner':
        # This run can miss its deadline. Require measured violations in
        # completed regimes and an independent proof on a strict prefix.
        assert losses(r)>=1
        w=json.loads((d/'witness.json').read_text())
        assert w['limits']==r['regime_limits'] and w['size']==16
        for axis in ('scan_mm','position_mm','rotation_deg','color'):
            assert sum(x[axis] for x in w['prefix'])/w['size'] > w['limits'][axis]
            assert sum(x[axis] for x in r['regime_metrics'].values())/6 > r['pooled_limits'][axis]
    if name=='strong_competent_baseline':
        assert losses(r)>=4
        for c in r['cases']:
            if c['family'][:3] in ('F01','F03','F04') or ('F02' in c['family'] and 'executed' not in c['id']):
                assert c['passed'],c
    counts=r['counts']
    matrix.append(f"| {name} | {r['reward']} | {r['elapsed_sec']:.3f} | {counts['pass']}/{counts['total']} | {len(r['regime_metrics'])} | {losses(r)} |")
print(*matrix,sep='\n')
for col in margins.values():
    for k,m in col.items():
        assert 15 <= m <= 24,(k,m)
times=[records[k]['elapsed_sec'] for k in cases[:5]]
for s in ('dev','fresh'):
    assert any(records[k]['elapsed_sec']*4 <= 540 for k in cases[:5] if k.startswith(s))
(d/'tables.md').write_text('\n'.join(table+['']+matrix)+'\n')
status=json.load(open('runs/r1/r0-status.json'))
for k in list(status):
    if k not in ['task_id','subdomain','stack','gpu_required','repo_url','commit_sha']: del status[k]
status.update(round=1, status='ready_for_b',wrong_controls_failed=len(records)-5,
              controls={k:v['reward'] for k,v in list(records.items())[5:]},
              strong_baseline_failed_regimes=losses(records['strong_competent_baseline']),
              winner_failed_regimes=losses(records['r0_winner']),
              winner_timed_out=True,winner_independent_accuracy_proof='runs/r1/verified/witness.json',
              post_validation_adjustment='Tightened worst rotation from 0.358 to 0.350 degrees, all scores reproduced.',
              docker_oracle_rewards=[records[k]['reward'] for k in cases[:5]],
              max_oracle_verify_sec=max(times),verifier_runtime_factor=round(600/max(times),4),
              inner_runtime_factor=round(540/max(times),5),
              minimum_verified_runtime_by_split_sec={s:min(records[k]['elapsed_sec'] for k in cases[:5] if k.startswith(s)) for s in ['dev','fresh']},
              headroom_percent=margins,dev_seed=31012721,
              fresh_seed=int(Path('runs/r1/final.seed').read_text()),evidence='runs/r1/verified',
              real_system_mechanisms=['rolling RGB-D readout under acceleration','normal-aware camera registration',
              'spatial shading and color adaptation','inverse-depth field calibration','novel-view disc rendering'])
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
