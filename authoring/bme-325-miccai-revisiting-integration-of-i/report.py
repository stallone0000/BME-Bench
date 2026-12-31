import json
import re
from pathlib import Path
from types import SimpleNamespace

seed=json.loads(Path('seed_spec.json').read_text())
task=Path('../../tasks')/seed['task_id']
assert Path('runs/held.py').read_text()==(task/'tests/verify.py').read_text().replace('main(671315 if','main(7381602 if')
assert 'interface OK' in Path('runs/dev1.log').read_text()
names=['Routing','Broken exams','False retention','False rejection','Readout drift']
caps=[.0468,.107,.244,.164,.0172]
limits=[[.053,.126,.273,.220,.027] for i in range(12)]
limits[4][:2]=[.095,.230]
for i in (9,11):limits[i]=[.120,.272,.300,.220,.030]

def parse(n):
    data=Path('runs',n+'.log').read_text()
    def get(k):
        return float(re.search('^'+k+' ([.0-9]+)',data,re.M).group(1))
    rows=[list(map(float,l.split()[1:6])) for l in data.splitlines() if re.match(r'^\d+ ',l)]
    means=[list(map(float,l.split()[1:6])) for l in data.splitlines() if l.startswith('mean ')]
    return SimpleNamespace(name=n, data=data, rows=rows, mean=means[0] if means else None, reward=get('reward'), secs=get('verify'), peak=get('peak')/2**30)

def nums(values):
    return ' | '.join(f'{v:.7f}' for v in values)
def failures(v,c):
    return [names[j] for j in range(5) if v[j]>c[j]]
def local(v):
    return [failures(row,c) for row,c in zip(v.rows,limits)]
def ratio(v,j):
    return max((r[j]/limits[i][j],i) for i,r in enumerate(v.rows))

runs=list(map(parse,['dev1','dev2','fresh1','fresh2']))
for v in runs:
    assert v.reward==1 and len(v.rows)==12 and not any(local(v)) and not failures(v.mean,caps)
    assert v.secs <=120 and v.peak<=3
    for j in range(5):
        for r in (v.mean[j]/caps[j],ratio(v,j)[0]):
            assert .76<=r<=.85,(v.name,j,r)
for a,b in [runs[:2],runs[2:]]:
    assert a.rows==b.rows and a.mean==b.mean

lines=[Path('narrative.md').read_text()]
out=lines.append
out('## Oracle proof\n')
out('| Clean run | Reward | Verifier seconds | 600 s factor | Peak GiB |\n|---|---:|---:|---:|---:|')
for v in runs:
    out(f'| {v.name} | {v.reward} | {v.secs:.3f} | {600/v.secs:.2f}× | {v.peak:.3f} |')
out('''
Both pairs agree exactly at printed precision for every regime and at full reported precision for every pooled loss. Headroom is 100 × (1 − loss / upper limit). For each worst-case lock, use the largest ratio across individual regimes, applying the relevant cap before taking the maximum. Percentages do not average easy regimes into the worst-case lock.

| Pooled loss | Cap | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|''')
for j,n in enumerate(names):
    cells=' | '.join(f'{v.mean[j]:.8f} | {100*(1-v.mean[j]/caps[j]):.2f}%' for v in runs[::2])
    out(f'| {n} | {caps[j]} | {cells} |')
out('''
| Worst lock | Dev regime | Error / cap | Margin | Fresh regime | Error / cap | Margin |
|---|---:|---:|---:|---:|---:|---:|''')
for j,n in enumerate(names):
    cells=[]
    for v in runs[::2]:
        r,i=ratio(v,j)
        cells.append(f'{i} | {v.rows[i][j]:.7f} / {limits[i][j]} | {100*(1-r):.2f}%')
    out('| '+n+' | '+' | '.join(cells)+' |')
out('''
Every run passed the discrete invariants with zero violations. These include frozen-source integrity, array shape and type, finite probabilities, empty-header suppression, row and column mass, and the hard bijection at each station. No percentage slack applies to a zero-violation requirement.

## Negative controls

The static model uses the trained singleton logits and a tag agreement estimate, with exact within-station permutation marginals. The strongest comparison uses robust ROI summaries and tissue templates, explicit clean/donor likelihoods, all 24 permutations, annealed six-step patient-specific re-estimation, leave-one-station-out quadratic gain trends, adjacent patch correlations, bidirectional donor smoothing and trust-aware routing. It receives the same calibrated scores as the reference. Its local alternating updates approximate inter-station assignment dependencies. Earlier, easier pilots without this texture and corruption coupling did not reliably distinguish the competent approach.

| Control | Reward | Verifier seconds | Peak GiB | Outcome |
|---|---:|---:|---:|---|''')
controls=list(map(parse,['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']))
for i,v in enumerate(controls):
    assert v.reward==0 and v.peak<=3
    if i<2:
        assert 'NotImplementedError' in v.data
        issue=['Unimplemented encoder hook','Independent assignment executable leaves both required hooks untouched'][i]
    else:
        assert len(v.rows)==12
        issue='Pooled failures on '+', '.join(failures(v.mean,caps))
    out(f'| {v.name} | {v.reward} | {v.secs:.3f} | {v.peak:.3f} | {issue} |')
strong=controls[-1]
ids=[i for i,a in enumerate(local(strong)) if len(a)>=2]
assert len(ids)>=4 and len(failures(strong.mean,caps))>=2
out('\nThe strong control breached two local limits together in regimes '+', '.join(map(str,ids))+'. The pass gate is conjunctive.\n')
out('| Numerical control | '+' | '.join(names)+' |\n|---|---:|---:|---:|---:|---:|')
for v in controls[2:]:out('| '+v.name+' | '+nums(v.mean)+' |')
out('\n## Per-regime evidence\n')
for v in [runs[0],runs[2],*controls[2:]]:
    out('### '+v.name+'\n')
    out('| ID | '+' | '.join(names)+' | Local failures |\n|---|---:|---:|---:|---:|---:|---|')
    for i,(r,err) in enumerate(zip(v.rows,local(v))):
        out(f'| {i} | '+nums(r)+' | '+(', '.join(err) or 'None')+' |')
    out('')
exec(Path('blind-note.py').read_text())
out('Logs are in runs/. This is a mechanical baseline gate. No frontier solver trial was conducted.')
Path('A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Regional dynamic contrast MR magnitude simulation','Observed-tag modulation and sparse pooling','Multi-slice self-attention and reciprocal image-header fusion','Joint contrast-phase reassembly and header rejection','Frozen series embedding and phase readout validation'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(ids))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
