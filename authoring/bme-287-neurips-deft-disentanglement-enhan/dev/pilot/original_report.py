from pathlib import Path
import ast,json,re
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
v=(task/'tests/verify.py').read_text()
def limits(key):
    return ast.literal_eval(re.search(key+r' = np.array\((\[.*?\])\)',v)[1])
limits1,limits2=limits('LIMIT'),limits('WORST')
axes=['Suppression','Subject','Change','Lateralization','Reconstruction']
def read(name):
    lines=(a/'results'/(name+'.log')).read_text().splitlines()
    rows=[list(map(float,line.split()[2:7]+line.split()[8:])) for line in lines if line.startswith('case ')]
    assert len(rows)==12
    d={l.split()[0]:l.split()[1:] for l in lines if l}
    return dict(rows=rows,mean=list(map(float,d['mean'])), worst=list(map(float,d['worst'])),
                elapsed=int(d['elapsed'][0]),peak=int(d['peak'][0]),reward=d['reward'][0],bounds=d['bounds'][0])
out=[]
def put(s=''):out.append(s)
put((a/'architecture.md').read_text())
runs=['oracle_dev1','oracle_dev2','oracle_fresh1','oracle_fresh2']
D,E,F,G=map(read,runs)
assert D['rows']==E['rows'] and F['rows']==G['rows'] and D['rows']!=F['rows']
put('## Oracle calibration\n')
put('Headroom is 100 × (ceiling − error) / ceiling. The worst value is the largest cohort error on that axis. Means give each cohort equal weight. Logs retain full precision.\n')
put('| Lock | Axis | Ceiling | Development | Margin | Independent | Margin |')
put('|---|---|---:|---:|---:|---:|---:|')
for key,ts in [('mean',limits1),('worst',limits2)]:
    for i,t in enumerate(ts):
        x,y=D[key][i],F[key][i]
        h,k=[100*(1-r/t) for r in (x,y)]
        put(f'| {key} | {axes[i]} | {t} | {x:.8f} | {h:.2f}% | {y:.8f} | {k:.2f}% |')
        assert 15<=h<=24 and 15<=k<=24,(key,i,h,k)
put('\n| Oracle run | Complete cohorts | Bounds | Wall s | Timeout factor | Peak MiB | Reward |')
put('|---|---:|---|---:|---:|---:|---:|')
for name in runs:
    r=read(name)
    assert r['elapsed']<=120 and r['reward']=='1.0' and r['bounds']=='True' and r['peak']<3*2**30
    put(f"| {name} | 12/12 | pass | {r['elapsed']} | {600/r['elapsed']:.1f}× | {r['peak']/2**20:.1f} | 1.0 |")
peaks=[max(row[i] for result in [D,F] for row in result['rows']) for i in [5,6,7]]
put(f'\nBoth repeats match every per-cohort floating result exactly. The largest absolute response, subject and reconstructed log amplitudes were {peaks[0]:.5f}, {peaks[1]:.5f} and {peaks[2]:.5f} against guards of 4, 2 and 4. Shape, finite-value, range and deployment integrity checks passed on every cohort. Physical guards are hard validity conditions. The ten error ceilings determine continuous margins.')
put('\n## Negative controls\n')
put('| Control | Suppression | Subject | Change | Lateralization | Reconstruction | Pooled misses | Regimes failing ≥2 | Reward |')
put('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    r=read(name)
    assert r['bounds']=='True' and r['reward']=='0.0'
    errs=r['mean']
    misses=sum(x>t for x,t in zip(errs,limits1))
    fails=[i for i,row in enumerate(r['rows']) if sum(x>t for x,t in zip(row,limits2))>=2]
    assert len(fails)>=4 and misses>=2
    put('| '+name+' | '+' | '.join(f'{v:.8f}' for v in errs)+f' | {misses}/5 | {len(fails)}/12 | 0.0 |')
put('\nThe strong control failed both subject and reconstruction ceilings in regimes '+', '.join(map(str,fails))+'. Cohort numbering starts at zero.\n')
put('| Regime | Subject | Reconstruction |')
put('|---:|---:|---:|')
for i,row in enumerate(r['rows']):
    put(f'| {i} | {row[1]:.8f} | {row[4]:.8f} |')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['200 Hz multichannel motor EEG source separation under electrode gain drift and dropout','Alternating gated precision fusion with static and dynamic transitions','Subject-conditioned rhythm reconstruction and lateralized response recovery'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(fails))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
