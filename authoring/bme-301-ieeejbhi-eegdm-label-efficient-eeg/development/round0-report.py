import json, math, re, hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
runs=root/'runs'
def result(name):
    lines=(runs/(name+'.log')).read_text().splitlines()
    data=json.loads(lines[-2])
    data['mem']=int(lines[-1])/1024**3
    if 'rows' in data:
        assert len(data['rows'])==12
        for i,column in enumerate(zip(*data['rows'])):
            assert all(math.isfinite(x) and x>=0 for x in column)
            assert abs(sum(column)/12-data['mean'][i]) < 1e-12
            assert max(column)==data['worst'][i]
        assert data['peak']<=130 and data['slew']<=65
        passed=not (violations(data['mean'],avg) or violations(data['worst'],worst))
        assert float(passed)==data['reward']
    return data
seed=json.loads((root/'seed_spec.json').read_text())
contract=(task/'environment/CONTRACT.md').read_text()
bounds=[line.split('|')[1:5] for line in contract.splitlines() if line.startswith('| ') and 'N(' in line]
labels=[row[0].strip() for row in bounds]
avg=[float(row[2]) for row in bounds]
worst=[float(row[3]) for row in bounds]
def margin(value,cap):
    return (1-value/cap)*100
def values(v):
    return ' | '.join(f'{x:.6f}' for x in v)
def violations(v,cap):
    return [labels[i] for i,(x,b) in enumerate(zip(v,cap)) if x>b]
def fmt(x):
    return ', '.join(x) or 'none'
def pair_count(x):
    return sum(len(violations(v,worst))>=2 for v in x['rows'])
def summary(tag):
    z=result(tag)
    if 'rows' not in z:
        return f"| {tag} | No return from fuse | — | — | 0.0 |"
    return f"| {tag} | {fmt(violations(z['mean'],avg))} | {sum(bool(violations(row,worst)) for row in z['rows'])}/12 | {pair_count(z)}/12 | {z['reward']:.1f} |"
def headroom(tag):
    x=result(tag)
    return '\n'.join(f'| {name} | {m:.6f} | {l:.3f} | {margin(m,l):.2f}% | {r:.6f} | {c:.3f} | {margin(r,c):.2f}% |' for name,m,l,r,c in zip(labels,x['mean'],avg,x['worst'],worst))
def table(tag):
    x=result(tag)
    rows=[r for r in (runs/(tag+'.log')).read_text().splitlines() if ' [' in r and not r.startswith(('mean','{'))]
    assert len(rows)==12
    return '\n'.join('| '+line.split()[0]+' | '+values(v)+' | '+fmt(violations(v,worst))+' |' for line,v in zip(rows,x['rows']))
oracles=['dev1','dev2','holdout1','holdout2','fresh1','fresh2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','adaptive_covariance']
checks=[result(x) for x in oracles]
for x in checks:
    print(x['seconds'],x['reward'],[round(margin(i,l),2) for i,l in zip(x['mean']+x['worst'],avg+worst)])
    assert x['reward']==1 and x['mem']<3 and x['seconds']<=120
    assert all(15<=margin(i,l)<=24 for i,l in zip(x['mean'],avg))
assert checks[0]['digest']==checks[1]['digest']!=checks[2]['digest']==checks[3]['digest']!=checks[4]['digest']==checks[5]['digest']
for tag in controls:
    print(summary(tag))
    assert result(tag)['reward']==0.
strong=result('strong_competent_baseline')
assert pair_count(strong)>=4 and len(violations(strong['mean'],avg))>=2
txt=(root/'architecture.md').read_text()
txt+='\nImage ID `'+(runs/'build.log').read_text().strip()+'`. Reference script SHA-256 `'+hashlib.sha256((task/'solution/solve.sh').read_bytes()).hexdigest()+'`.\n'
assert 'maximum absolute error 0.0' in (runs/'equivalence.log').read_text()
assert 'max error 0.0' in (runs/'equivalence.log').read_text()
assert (runs/'holdout.seed').read_text().strip() in txt
assert (runs/'fresh.seed').read_text().strip() in txt
for tag in ['dev1','holdout1','fresh1']:
    txt+='\n## '+('Development' if tag=='dev1' else 'Initial stress' if tag=='holdout1' else 'Independent final stress')+' margins\n\n'
    txt+='| Error | Mean | Limit | Headroom | Maximum | Cap | Headroom |\n|---|---:|---:|---:|---:|---:|---:|\n'+headroom(tag)+'\n\n'
    z=result(tag)
    txt+=f"Absolute voltage reached {z['peak']:.4f} of 130 µV ({margin(z['peak'],130):.2f}% reserve). Absolute slew reached {z['slew']:.4f} of 65 µV/sample ({margin(z['slew'],65):.2f}% reserve). Schema, finite output, voltage and slew each passed in 96/96 calls.\n"
txt+='''
## Repeatability and resources

| Run | Reward | Seconds | Timeout factor | Peak GiB | Prediction SHA-256 |
|---|---:|---:|---:|---:|---|
'''
for tag,z in zip(oracles,checks):
    txt+=f"| {tag} | {z['reward']} | {z['seconds']:.2f} | {600/z['seconds']:.1f}× | {z['mem']:.3f} | `{z['digest']}` |\n"
txt+='''
## Controls

| Control | Failing pooled metrics or interface | Regimes failing any cap | Regimes failing at least two caps | Reward |
|---|---|---:|---:|---:|
'''+ '\n'.join(map(summary,controls))+'\n'
txt+='\n| Control | Lost | Extraneous | Slope | Slow | Weak |\n|---|---:|---:|---:|---:|---:|\n'
for tag in controls[2:]:
    z=result(tag)
    if 'mean' in z:
        txt+='| '+tag+' | '+values(z['mean'])+' |\n'
for tag in ['dev1','holdout1','fresh1','strong_competent_baseline','adaptive_covariance']:
    txt+='\n### '+tag+'\n\n| Regime | Lost | Extraneous | Slope | Slow | Weak | Over cap |\n|---|---:|---:|---:|---:|---:|---|\n'+table(tag)+'\n'
(root/'A-REPORT.md').write_text(txt)
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['channel-conditioned bidirectional diagonal state-space velocity pretraining','frozen gate mean and sample deviation pooling','subject-specific latent inversion and multilead artifact separation','joint spike and slow-wave morphology reconstruction'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=pair_count(strong))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
