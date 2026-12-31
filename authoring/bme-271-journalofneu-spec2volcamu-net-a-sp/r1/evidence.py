"""Recheck final evidence against the locked task and produce private tables."""
import json,hashlib,sys,ast
from pathlib import Path
a = Path(__file__).resolve().parents[1]
t = a.parents[1]/'tasks'/a.name
runs = a/'r1-runs'
sha=lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
for line in (a/'r1/locked.sha256').read_text().splitlines():
    digest,path=line.split()
    assert sha(t/path)==digest, path
for path in (t/'tests').iterdir():
    fresh=(a/'r1/validation'/path.name).read_text()
    assert path.read_text().replace('seed_tag=169451823','seed_tag=3518163603')==fresh
assert sha(a/'a-controls/r0_winner/model.py')=='bc4aee75006d97c0dfcce3873027dc7cc7608d60b48d0d3604a395a6d8c75ff9'
def fetch(label,reward):
    root=runs/label
    assert float((root/'reward.txt').read_text())==reward,label
    data=json.loads((root/'results.json').read_text())
    assert bool(data['counts']['fail']) != bool(reward)
    return data
def numeric(d):
    return {c['id']:c['metrics'] for c in d['cases'] if c['id'].startswith('R') and 'metrics' in c}
def verify(d):
    vals=numeric(d)
    assert len(vals)==6
    checks = [c for c in d['cases'] if c['family'] in ('integrity_and_anti_bypass','interface_determinism_isolation')]
    assert len(checks)==7 and all(c['passed'] for c in checks)
    return sum(not c['passed'] for c in d['cases'] if c['id'] in vals)
panels=['dev1','dev2','fresh1','fresh2']
oracle={name:fetch(name,1.) for name in panels}
cfg=ast.parse((t/'tests/workloads.py').read_text())
p,r=[ast.literal_eval(n.value) for n in cfg.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Dict)]
metrics=list(p)
margins=[]
for label,d in oracle.items():
    assert verify(d)==0
    assert d['summary']['elapsed_sec']<=150
    for key,limits in [('pooled',p),('max_regime',r)]:
        for k in metrics:
            x=[v[k] for v in numeric(d).values()]
            result=max(x) if key=='max_regime' else sum(x)/len(x)
            assert abs(result-d['summary'][key][k])<1.e-12
            h=100*(1-result/limits[k])
            assert 15 <= h <= 24
            margins.append(h)
for prefix in ('dev','fresh'):
    assert numeric(oracle[prefix+'1'])==numeric(oracle[prefix+'2'])
    for k in ('pooled','max_regime'):
        assert oracle[prefix+'1']['summary'][k]==oracle[prefix+'2']['summary'][k]
elapsed=max(d['summary']['elapsed_sec'] for d in oracle.values())
rss=max(d['summary']['peak_rss_mib']['total'] for d in oracle.values())
print('Oracle margins, worst time, runtime factor and peak memory',min(margins),max(margins),elapsed,600/elapsed,rss)
rows=[]
for name,d in oracle.items():
    x=d['summary']
    rows.append(f"| {name} | 18/18 | {x['elapsed_sec']:.3f} | {600/x['elapsed_sec']:.2f}× | {x['peak_rss_mib']['total']:.2f} |")
table=['| Run | Passed | Seconds | 600 s / elapsed | MiB |','|---|---:|---:|---:|---:|']+rows
table+=['','| Metric | Lock | Limit | Dev | Dev margin | Fresh | Fresh margin |','|---|---|---:|---:|---:|---:|---:|']
for k in metrics:
    for key,limits in [('pooled',p),('max_regime',r)]:
        row=f'| {k.title()} | {key.replace("_"," ")} | {limits[k]} |'
        for name in ('dev1','fresh1'):
            v=oracle[name]['summary'][key][k]
            row+=f' {v:.6f} | {100*(1-v/limits[k]):.2f}% |'
        table.append(row)
(a/'r1/oracle.md').write_text('\n'.join(table)+'\n')
if '--oracle' in sys.argv:sys.exit()
labels=['strong_competent_baseline','per_run_nominal_cap','decoupled_or_static','standalone_bypass','nop','r0_winner']
table=['| Control | Reward | Regimes failed | Source | Volume | Structure | Active | Quiet | Seconds |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
report={}
for name in labels:
    d=fetch(name,0.)
    x=d['summary']
    if name in ('standalone_bypass','nop'):
        assert not numeric(d)
        if name=='standalone_bypass':
            assert x['aborted_early']=='integrity_check_failed' and 'Interface OK' in (runs/name/'run.log').read_text()
        else: assert 'NotImplementedError' in str(d)
        failed='—'
        vals=' — |'*5
    else:
        n=verify(d)
        assert n>=4
        failed=f'{n}/6'
        vals=''.join(f' {x["pooled"][k]:.5f} |' for k in metrics)
    table.append(f'| `{name}` | 0.0 | {failed} |{vals} {x["elapsed_sec"]:.3f} |')
    report[name]={'reward':0.0,'numeric_failures':None if failed=='—' else n}
(a/'r1/control.md').write_text('\n'.join(table)+'\n')
replay=fetch('replay_original',1.)
harbor=json.loads((a/'r1/harbor-original.json').read_text())
assert len(numeric(replay))==12 and numeric(replay)==numeric(harbor)
assert replay['summary']['pooled']==harbor['summary']['pooled']
print('Replay matches Harbor for all 60 regime scores and 5 pooled errors.')
status=json.loads((a/'r1/previous-A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=len(report),controls=report,
              strong_baseline_failed_regimes=report[labels[0]]['numeric_failures'],
              dev_seed=169451823,validation_seed=3518163603,
              oracle_rewards=[1.,1.,1.,1.],min_margin_percent=round(min(margins),2),
              max_margin_percent=round(max(margins),2),runtime_headroom=round(600/elapsed,2),
              max_elapsed_sec=elapsed,max_peak_mib=rss,regimes=6,subjects_per_regime=18,
              r0_archive_replay=1.,r0_winner=0.,evidence='r1-runs/')
status['real_system_mechanisms']=[
    'run-specific cap displacement and spectral shifts with changing interference',
    'directional convolution and temporal attention on regional spectra',
    'history-dependent network gain and conservative vascular redistribution',
    'four-direction spatial state scan with tissue masking']
(a/'r1/status.json').write_text(json.dumps(status,indent=2)+'\n')
