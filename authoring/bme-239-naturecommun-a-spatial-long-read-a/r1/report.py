"""Check the frozen evidence and write the Round 1 release report."""
import json, hashlib,subprocess
from margins import axes,base,task,limits,load,scores,margins

author=base.parent
names=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs=['dev','dev2','unseen','unseen2']
subprocess.run(['sha256sum','-c',str(base/'freeze.sha256')],cwd=task,check=True)
seed=int((base/'validation-seed').read_text())
assert seed not in (4187110,16318627,479400972)
for p in (task/'tests').rglob('*'):
    if p.is_file():
        v=base/'validation'/p.relative_to(task)
        assert p.read_text().replace('seed = 4187110 +',f'seed = {seed} +')==v.read_text()
assert load('replay')['reward']==1.
for name in names+runs:
    x=load(name)
    assert float((base/name/'reward.txt').read_text())==x['reward']==float(name in runs)
    assert 'Interface OK' in (base/name/'log').read_text()
    if name=='standalone_bypass':
        assert 'ANTI_BYPASS' in str(x)
        continue
    assert x['families']['structural_invariants']==dict(total=8,fail=0,**{'pass':8})
    assert len(x['regimes'])==6
    rows=scores(name)
    for r in x['regimes']:
        assert r['passed']==all(r['metrics'][k]<=limits[r['name']][k] for k in axes)
    for a in axes:
        assert sum(r['metrics'][a] for r in x['regimes'])/6==x['aggregates'][a]
    if name in runs:
        assert x['runtime_sec']<=145 and x['counts']['pass']==19
    elif name in names[:3]:
        assert sum(not z['passed'] for z in x['regimes'])>=4
for name in ['dev','unseen']:
    assert load(name)['cases']==load(name+'2')['cases']
    ms=margins(name)
    print(name,'all margins',min(min(z.values()) for z in ms.values()),max(max(z.values()) for z in ms.values()))
    for k in axes:
        assert 15<=ms['pooled'][k]<=24
        assert 15<=min(row[k] for key,row in ms.items() if key!='pooled')<=24
        assert max(row[k] for row in ms.values())<=28

lines=[(base/'report-intro.md').read_text().strip().replace('SEED',str(seed)),
       '', '## Docker verification', '',
       '| Run | Reward | Checks | Seconds | Regimes failed | Spatial | Identity | Family | Phantom | Lost rep |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for name in runs+names:
    x=load(name)
    count=x['counts']
    failed=str(sum(not z['passed'] for z in x['regimes'])) if x['regimes'] else 'init'
    vals=[f"{x['aggregates'][k]:.6f}" for k in axes] if x['aggregates'] else ['—']*5
    lines.append('| '+' | '.join([name,str(x['reward']),f"{count['pass']}/{count['total']}",str(x['runtime_sec']),failed]+vals)+' |')
worst=max(load(n)['runtime_sec'] for n in runs)
lines+=['',f'Unrounded case records matched within both pairs of runs. The slowest full verification took {worst:.3f} seconds, giving {580/worst:.2f}× against the 580 s internal deadline and {600/worst:.2f}× against the 600 s outer limit. These timings include panel generation, transport, inference and grading. Solution installation and smoke are separate.', '',
'## Continuous limits and margins','',
'Headroom is 100 × (1 − measured loss / ceiling). For each axis, the smallest regime headroom identifies the binding regime. The pooled comparison is separate. The tables show the measured losses followed by headroom percentages. All gates use unrounded values.']
for name in ['dev','unseen']:
    lines+=['','### '+name,'','| Regime | Spatial | Identity | Family | Phantom | Lost rep |','|---|---:|---:|---:|---:|---:|']
    ms=margins(name)
    for k,row in scores(name).items():
        lines.append('| '+k+' | '+' | '.join(f"{row[z]:.6f} ({ms[k][z]:.2f}%)" for z in axes)+' |')
    lines+=['| Binding by regime | '+' | '.join(f"{min(r[z] for k,r in ms.items() if k!='pooled'):.2f}%" for z in axes)+' |']
lines+=['','## Reproduction','',(base/'reproduce.md').read_text().strip()]
(author/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((author/'r0-archive/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=len(names),
              strong_baseline_failed_regimes=sum(not r['passed'] for r in load(names[1])['regimes']),
              controls={k:load(k)['reward'] for k in names}, validation_seed=seed,
              oracle={k:{z:load(k)[z] for z in ['reward','runtime_sec']} for k in runs},
              runtime_margin=round(580/worst,3),real_system_mechanisms=[
              'spatial split-tag alignment and UMI inference','matched fragment and mapped long-read aliquots',
              'causal four-batch family membership with irreversible labels','splice-aware global representative selection'],
              manifest_sha256=hashlib.sha256((base/'freeze.sha256').read_bytes()).hexdigest())
(author/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
