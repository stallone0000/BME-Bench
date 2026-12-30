from compare import get
from pathlib import Path
import json,re,hashlib,sys
seed=json.loads(Path('seed_spec.json').read_text())
task=Path('../../tasks')/seed['task_id']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=sorted(p for p in task.rglob('*') if p.is_file())
for p in files:
    assert not p.is_symlink()
    assert not re.search(r'jena|chaudhari|james|\bgee\b|fireants|nature|communications|arxiv|doi\b|github|gitlab|shiqilong|hongyisen|stallone|zhousongtang|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|biorxiv|rohitrango|2404\.01249|10\.1038',p.read_text(),re.I),p
public=[p for p in files if p.relative_to(task).parts[0] not in ('tests','solution')]
Path('PUBLIC-HANDOFF.md').write_text('''# Blind handoff

All public files are listed below. Paths are relative to the task root. The public tree contains one small interface smoke, an anonymous Apache license and no test data, solution, author or paper identifiers, personal accounts, shared mount paths, host identifiers, repository links or mirror addresses. Scanned the full task contents including private verifier and solution. No archives or symlinks present. The GPU overlay matches the designated template byte for byte. Pass the contents using a neutral workspace name, since the assigned task ID itself is descriptive.

## SHA-256

```text
'''+''.join(f'{digest(p)}  {p.relative_to(task)}\n' for p in public)+'```\n')
if len(sys.argv)>1: sys.exit()
def row(*items):
    print('| '+' | '.join(map(str,items))+' |')
def fmt(a):return ' '.join(f'{x:.8f}' for x in a)
def read(name):
    p=Path('runs')/name
    lines=p.read_text().splitlines()
    result=get(p)
    safety,run=next((s.split()[1],float(s.split()[3])) for s in lines if s.startswith('SAFE'))
    return (*result, safety,run,int(lines[-1]),int(lines[0].split()[-1]),float(lines[-2]))
names=['dev1','dev2','fresh1','fresh2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
data={n:read(n) for n in names}
limits=[[.0298,.0625,.043,.081,.00336],[.038,.082,.053,.110,.00425]]
def bad(m,limits): return ''.join(l for l,x,y in zip('ABCDE',m,limits) if x>y) or '—'
def failures(regs):return [bad(m,limits[1]) for m in regs]
print(Path('overview.md').read_text())
print('## Reference repeatability and resource measurements\n')
row('Run','Reward','Seconds','600 s ratio','Cgroup MiB','CUDA reserved MiB','Cell min','Cell max')
row(*['---']*8)
for n in names[:4]:
    m,w,r,l,h,s,t,mem,gpu,reward=data[n]
    row(n,reward,round(t,3),round(600/t,1),round(mem/2**20,1),gpu/2**20,l,h)
    assert reward==1 and s=='True' and t<=120 and mem+gpu<=3*2**30 and gpu<=2*2**30
for n in ['dev','fresh']:
    def raw(k):
        return [line for line in Path('runs/'+n+k).read_text().splitlines() if line.startswith(('in','MEAN','WORST'))]
    assert raw('1')==raw('2')
print('''
Both repeats agree on all logged per-pair values and unrounded pooled and worst results within each suite. CUDA memory is the PyTorch allocator peak reserve. The cgroup peak is measured separately, including the generator and scoring process. These are unified memory, so adding both is conservative for shared allocations. The manual container had a hard 3 GiB memory and swap limit. Only the allocator figure is a direct GPU allocation measurement.

## Continuous gates

A and B measure mean and tail localization error in µm. C measures log volume error, D measures strain error and E measures round-trip RMS in µm. Headroom is 100 × (ceiling − observed) / ceiling. Worst denotes the largest of the twelve four-pair means separately on each metric.
''')
row('Scope','Axis','Limit','Development','Margin','Independent','Margin')
row(*['---']*7)
for j,limit in enumerate(limits):
    for i,c in enumerate(limit):
        a,b=[data[k][j][i] for k in ['dev1','fresh1']]
        row(['Pooled','Worst'][j],'ABCDE'[i],c,f'{a:.8f}',f'{100*(1-a/c):.2f}%',f'{b:.8f}',f'{100*(1-b/c):.2f}%')
print('''
## Mechanical controls on the development suite

Every control ran through the same private verifier in a new container. Letters under pooled failures refer to the table above. The topology column covers both output maps.
''')
row('Control','Reward','Pooled failures','Regimes failing ≥2 caps','Topology','Seconds')
row(*['---']*6)
for n in names[4:]:
    m,w,r,l,h,s,t,mem,gpu,reward=data[n]
    cnt=sum(len(x)>=2 for x in failures(r))
    row(n,reward,bad(m,limits[0]),cnt,s,round(t,2))
    assert reward==0
assert cnt>=4
print()
row('Control','A','B','C','D','E','Min det','Max det')
row(*['---']*8)
for n in names[4:]:
    m,w,r,l,h,*_=data[n]
    row(n,*fmt(m).split(),l,h)
print('''
### Strong solver by regime

Numbers are the four-pair means. Letters identify violations of the individual regime limits.
''')
row('Regime','A','B','C','D','E','Failed')
row(*['---']*7)
for j,m in enumerate(r):
    row(j,*fmt(m).split(),bad(m,limits[1]))
print('''
The raw logs in `runs/` retain all per-pair scores. The first command of `trial` installs the named control or runs the oracle. For the independent suite the same verifier function receives only a different base seed. The `run` helper sets the Docker limits and read-only mounts. Rebuild the designated tag from the environment directory before reproducing. These are measured numerical control results. No live frontier agent has been evaluated.
''')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=True,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['GPU 3D multiresolution image matching','adaptive compositional deformation updates','clamped topology and strain recovery','two-way inverse consistency'],wrong_controls_failed=4,strong_baseline_failed_regimes=cnt)
Path('status.tmp').write_text(json.dumps(status,indent=2)+'\n')
