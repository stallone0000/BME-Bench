from pathlib import Path
from ast import literal_eval
import json,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
source=(t/'tests/check.py').read_text()
stress=(a/'stress/check.py').read_text()
s=int(re.search(r'passed=run\((\d+),',stress).group(1))
assert source.replace('run(7900100,',f'run({s},')==stress
limits=[literal_eval(re.search(rf'{label}=np.array\((.*)\)',source).group(1)) for label in ('LIMIT','CEILING')]
def log(name):
    lines=(a/'logs'/f'{name}.log').read_text().splitlines()
    result={'rows':[]}
    for line in lines:
        if not line: continue
        key,*vs=line.split()
        if key=='regime':result['rows'].append(list(map(float,vs[1:])))
        if key in ['pool','worst']:result[key]=list(map(float,vs))
        if key in ['runtime','peak_bytes','reward']:result[key]=float(vs[0])
        if key=='digest':result[key]=vs[0]
        if key=='violations':result[key]=list(map(int,vs))
    if 'rows' in result and result['rows']:
        assert len(result['rows'])==12
        assert result['violations']==[sum((2*v+sum(row))/6>c for v,c in zip(row,limits[1])) for row in result['rows']]
    else: assert 'audit must exercise' in '\n'.join(lines)
    return result
oracle=[log(k) for k in ['dev2','dev3','stress2','stress3']]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
control=[log(k) for k in controls]
for record in oracle:
    assert record['reward']==1 and record['runtime']<=120 and record['peak_bytes']<=3*1024**3
for k in [0,2]:
    for label in ['rows','pool','worst','digest']:assert oracle[k][label]==oracle[k+1][label]
for record in control:assert record['reward']==0
strong=control[-1]
failed=sum(x>=2 for x in strong['violations'])
assert failed>=4
parts=[(a/'architecture.md').read_text()]
def row(*fields):
    parts.append('| '+' | '.join(map(str,fields))+' |')
def table(*fields):
    parts.append('')
    row(*fields)
    row(*(['---']*len(fields)))
def numbers(v):return [f'{x:.8f}' for x in v]
parts.append('## Final mechanical results')
parts.append(f'\nDocker on ARM64, 2 CPUs, 3 GiB hard cap, network off, no GPU. Build the environment with tag bmebench-a-{a.name}:dev. From this directory run ./run.sh nop standalone_bypass decoupled_or_static strong_competent_baseline dev2 dev3 stress2 stress3. Each job uses a fresh container. The stress override changes only the cohort seed base from 7900100 to {s}. Each suite uses 12 populations of 16 cohorts, or 98,304 patients and 4,718,592 audited floats. Raw run logs are in logs/. Timing is verifier Python elapsed time, including reference evaluation and the candidate subprocess. Cgroup memory.peak includes compilation and process overhead.')
table('Suite','Repeat','Reward','Seconds','600 s ratio','Peak MiB','SHA-256 of all returned tensor bytes')
for k,rec in enumerate(oracle):
    row('Dev' if k<2 else 'Fresh',1+k%2,rec['reward'],round(rec['runtime'],2),round(600/rec['runtime'],2),round(rec['peak_bytes']/2**20,1),rec['digest'])
parts.append('\nAll four runs pass the model usage, type, numerical, assignment and exact pattern locks. These invariants have no relative slack. Headroom is 100 × (limit − observed) / limit. Worst means the largest population safety score for that block. Lower is better.')
axes=['Endpoint','Survival','Reconstruction','Attribution']
table('Aggregation','Axis','Limit','Dev','Margin','Fresh','Margin')
for i,key in enumerate(['pool','worst']):
    for j,name in enumerate(axes):
        lim=limits[i][j]
        fields=[]
        for r in oracle[::2]:
            v=r[key][j]
            margin=100*(1-v/lim)
            fields.extend([f'{v:.8f}',f'{margin:.2f}%'])
            print(key,name,margin)
            if i<2:assert 15<=margin<=24
        row(key,name,lim,*fields)
table('Control','Reward','Lock',*axes,'Populations missing ≥2 ceilings')
for name,r in zip(controls,control):
    if 'pool' in r:row(name,r['reward'],'balance',*numbers(r['pool']),sum(x>=2 for x in r['violations']))
    else:row(name,r['reward'],'model calls',*['—']*5)
parts.append('\nStrong baseline safety scores by population. The missed count uses the population safety ceilings, separately from pooled limits.')
table('Population',*axes,'Missed')
for i,values in enumerate(strong['rows']):row(i+1,*numbers([(2*v+sum(values))/6 for v in values]),strong['violations'][i])
parts.append('\nThese tests establish discrimination against the measured baselines. No frontier agent or blind Role B pass was run by Role A.\n')
(a/'A-REPORT.md').write_text('\n'.join(parts))
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['masked multimodal attention and cross-decoding','censoring-aware landmark and tied survival scores','optional-modality attribution','jointly balanced matched reader assignment'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
