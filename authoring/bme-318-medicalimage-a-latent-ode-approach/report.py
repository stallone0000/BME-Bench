from pathlib import Path
import json,re,hashlib
seed=json.loads(Path('seed_spec.json').read_text())
task=Path('../../tasks')/seed['task_id']
text=(task/'environment/CONTRACT.md').read_text()
limits=[[float(x) for x in line.split('|')[2:-1]] for line in text.splitlines() if line.startswith(('| Pooled |','| Each regime |'))]
assert len(limits)==2 and all(len(row)==6 for row in limits)
def read(label):
    log=Path(label+'.log').read_text()
    return (json.loads(log.splitlines()[0]) if log.startswith('{') else {},
            float(re.search(r'reward ([01]\.0)',log)[1]),
            int(re.search(r'peak (\d+)',log)[1]),
            float(re.search(r'verification seconds (\S+)',log)[1]) if 'verification seconds' in log else None)
def render(row):return ' | '.join(f'{x:.8g}' for x in row)
def slack(row,lim):return [100*(1-x/y) for x,y in zip(row,lim)]
def pct(vals):return ' | '.join(f'{x:.3f}%' for x in vals)
pairs=[('Dev','35719','dev2','dev3'),('Calibration check','90134077','fresh2','fresh3'),('Blind','55381064','blind1','blind2')]
header='| Position | Normal | Acceleration | Volume | Strain | Timing |'
s=Path('architecture.md').read_text()+'''
## Repeated container runs

The development and calibration-check cohorts informed the limits. The first calibration check cleared binary grading but had under 15% margin on three worst-regime errors. Limits were revised before the third, independent blind seed was run. The motion estimator did not change between these cohorts. Each pair below has equal JSON metrics including all 72 regime errors. Peak is the whole-container cgroup memory. The command uses a 3 GiB cap and no GPU. The task parser in Harbor 0.28.0 accepted the configuration.

| Suite | Seed | Logs | Rewards | Seconds | Peak MiB | Minimum timeout factor | Invalid subjects |
|---|---:|---|---|---|---|---:|---|
'''
rows=[]
for name,code,a,b in pairs:
    d,x,u,t=read(a)
    f,y,v,r=read(b)
    assert d==f and x==y==1 and not d['invariant_failures']
    assert max(t,r)<=120 and max(u,v)<3*2**30
    s+=f'| {name} | {code} | {a}, {b} | {x}, {y} | {t:.2f}, {r:.2f} | {u/2**20:.2f}, {v/2**20:.2f} | {600/max(t,r):.2f}× | 0, 0 |\n'
    rows.append((name,d))
s+='''
## Continuous and hard gates

Headroom is 100 × (limit − error) / limit. Worst is the maximum of the 12 regime means separately in each column. Display values are rounded. The verifier uses full precision.

| Suite and statistic '''+header+'\n|---|---:|---:|---:|---:|---:|---:|\n'
for j,mode in enumerate(['pooled','worst']):
    s+=f'| Limit {mode} | {render(limits[j])} |\n'
    for name,d in rows:
        row=d['pooled'] if not j else list(map(max,zip(*d['regimes'])))
        h=slack(row,limits[j])
        assert min(h)>=15 and max(h)<=24,(name,h)
        s+=f'| {name} {mode} | {render(row)} |\n| {name} headroom | {pct(h)} |\n'
s+='''
The discrete requirements permit zero failures. Each run passed all 360 interface/finite checks, all 360 clock bounds and centering checks, both cavity EF and volume checks per subject, every orientation test and all frozen-source checks. Each run passed 6 pooled and 72 per-regime comparisons.

## Negative controls on development

The two integration failures terminate before quantitative scoring. The remaining controls produce finite model outputs. Counts include all regimes exceeding any local ceiling and the subset exceeding two or more.

| Control | Reward | Invalid cases | Pooled failures | Local failures | Local multi-axis | Failure |
|---|---:|---:|---:|---:|---:|---|
'''
table='\n| Pooled control errors '+header+'\n|---|---:|---:|---:|---:|---:|---:|\n'
counts={}
controls=['nop','standalone_bypass','decoupled_or_static','robust_joint','strong_competent_baseline']
for k in controls:
    d,reward,mem,wall=read(k)
    assert reward==0
    if not d:
        assert 'NotImplementedError' in Path(k+'.log').read_text()
        s+=f'| {k} | 0.0 | — | — | — | — | starter forward reached |\n'
        continue
    counts[k]=[sum(x>y for x,y in zip(v,limits[1])) for v in d['regimes']]
    n=sum(c>=2 for c in counts[k])
    m=sum(c>0 for c in counts[k])
    q=sum(x>y for x,y in zip(d['pooled'],limits[0]))
    assert n>=4 and q>=2
    s+=f"| {k} | 0.0 | {len(d['invariant_failures'])} | {q}/6 | {m}/12 | {n}/12 | quantitative |\n"
    table+=f"| {k} | {render(d['pooled'])} |\n"
s+=table+'\nLocal axis failure counts by regime, in the order described above.\n\n'
for k,v in counts.items():s+='* '+k+' — '+', '.join(map(str,v))+'\n'
s+='''
## Handoff

The file manifest is in PUBLIC-HANDOFF.md. No real frontier-agent attempt was run. These are mechanical discrimination and reproducibility results, with no guarantee about the performance of a particular future agent.
'''
Path('A-REPORT.md').write_text(s)
obj=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['heart-rate conditioned phase integration','neural vector field and graph-based biventricular motion decoding','irregular cine slice clock and motion inference','oriented mesh geometry, volume, strain and acceleration'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(x>=2 for x in counts['strong_competent_baseline']))
Path('A-STATUS.json').write_text(json.dumps(obj,indent=2)+'\n')
