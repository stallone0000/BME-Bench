from pathlib import Path
import hashlib, re, json
from stats import read, pooled, worst
a=Path(__file__).resolve().parent
t=a.parents[1]/"tasks"/a.name
e=a/"final-runs"
public=[t/"instruction.md", t/"task.toml", *sorted((t/"environment").rglob("*"))]
public=[f for f in public if f.is_file()]
banned=r'shiqilong|hongyisen|stallone|zhousongtang|labdata|spark-7873|/data/shared|/home/|https?://|arxiv|\bdoi\b|biorxiv|track2map|miccai|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|styufo|tianyi|bonilla|mazomenos|stoyanov|schmidt|mohareri|\bbano\b|vasconcelos|github|gitlab|stereomis|cotracker'
for f in t.rglob("*"):
    assert not f.is_symlink()
    if f.is_file():
        assert not re.search(banned,str(f.relative_to(t))+' '+f.read_text(),re.I),f
manifest='\n'.join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(t)}" for f in public)
(a/"PUBLIC-HANDOFF.md").write_text(f"""# Public handoff

The anonymous CPU package includes {len(public)} public files. Review covered all files in the task, including hidden tests and the reference. No identifying paper title, author, venue, URL, paper identifier, local username, host, private path, group or mirror was found in their contents. There are no task symlinks, archives, embedded metadata blobs, or duplicate paper copies. The required external task ID remains on the host directory. The build copies only the Python files and contract into the workspace.

Harbor 0.28.0 accepts the TOML. The starter smoke session checks two frames for shapes only. The reference updates both submitted files. Private links and the paper/code crosswalk remain in the authoring area.

## SHA-256 relative to the task directory

```text
{manifest}
```
""")
keys=['Center (mm)','Angle (deg)','Surface (mm)','Overlay (px)','Stretch']
values=[line.split('|')[3:5] for line in (t/'environment/CONTRACT.md').read_text().splitlines() if line.startswith('|') and line.endswith('|') and line.split('|')[3].startswith('0.')]
limits=[list(map(float,col)) for col in zip(*values)]
assert len(values)==5
def load(name):
    f=e/(name+'.log')
    txt=f.read_text().splitlines()
    rows=read(f)
    assert len(rows)==12
    d={line.split()[0]:line.split()[1:] for line in txt if line}
    p=list(map(float,d['pooled'][:5]))
    w=list(map(float,d['pooled'][6:]))
    assert all(abs(x-y)<1.e-12 for x,y in zip(p+w,pooled(rows)+worst(rows)))
    return dict(name=name,rows=rows,p=p,w=w,ext=d['physical'][1:],sec=float(d['elapsed'][0]),mb=int(txt[-1])/2**20,reward=int(d['reward'][0]))
dev,dev2,fresh,fresh2=oracle=[load(s) for s in ('dev1','dev2','fresh1','fresh2')]
for x,y in [(dev,dev2),(fresh,fresh2)]:
    assert x['reward']==y['reward']==1
    for k in ('rows','p','w','ext'):
        assert x[k]==y[k],k
ctrl=[load(s) for s in ('nop','standalone_bypass','decoupled_or_static','strong_competent_baseline')]
def failed(row,cap):
    return [k for k,x,y in zip(keys,row,cap) if x>y]
def fmt(row):
    return '|'.join(f'{float(x):.8f}' for x in row)
out=[]
def line(x=''):
    out.append(x)
line((a/'overview.md').read_text())
line('## Repeated clean runs')
line()
line('The dev seed is 85127. The independent stress seed is '+(e/'fresh.seed').read_text().strip()+'. Only the master seed in a private copy of verify.py changes. Each pair matched on all 60 regime values at full printed precision, pooled values, maxima, validity extrema and reward. Timing and memory are diagnostic.')
line()
line('|Run|Reward|Verifier seconds|600 s / elapsed|Container peak MiB|')
line('|---|---:|---:|---:|---:|')
for x in oracle+ctrl:
    line(f"|{x['name']}|{x['reward']}.0|{x['sec']:.3f}|{600/x['sec']:.2f}×|{x['mb']:.2f}|")
assert max(x['sec'] for x in oracle)<=120
assert max(x['mb'] for x in oracle+ctrl)<3072
line()
line('## Quantitative limits')
line()
line('All five errors are minimized. Headroom is 100 × (limit − measured) / limit. For the regime lock the measured value is the maximum across all twelve regimes on that axis.')
line()
line('|Lock|Axis|Limit|Dev|Margin|Fresh|Margin|')
line('|---|---|---:|---:|---:|---:|---:|')
for key,label,cap in zip(('p','w'),('Pooled','Maximum'),limits):
    for axis,c,x,y in zip(keys,cap,dev[key],fresh[key]):
        m,n=100*(1-x/c),100*(1-y/c)
        print(label,axis,m,n)
        assert 15<=m<=24 and 15<=n<=24
        line(f'|{label}|{axis}|{c}|{x:.8f}|{m:.2f}%|{y:.8f}|{n:.2f}%|')
line()
line('Hard geometry and interface checks are binary and require zero violations. All oracle frames passed dimensions, finiteness, pose composition, control bounds, positive depth range and both triangle orientations. There is no percentage allowance for invalid frames.')
line()
line('|Run|max rotation rad ≤0.25|max translation twist mm ≤12|max absolute control mm ≤18|min Z mm ≥20|max Z mm ≤120|min signed determinant mm² >0|')
line('|---|---:|---:|---:|---:|---:|---:|')
for x in (dev,fresh):
    line('|'+x['name']+'|'+fmt(x['ext'])+'|')
line()
line('## Control results')
line()
line('|Control|Center|Angle|Surface|Overlay|Stretch|Pooled misses|Regimes missing ≥2 caps|Reward|')
line('|---|---:|---:|---:|---:|---:|---|---:|---:|')
for x in ctrl:
    assert x['reward']==0
    misses=failed(x['p'],limits[0])
    n=sum(len(failed(r,limits[1]))>=2 for r in x['rows'])
    line('|'+x['name']+'|'+fmt(x['p'])+'|'+', '.join(misses)+f'|{n}|0.0|')
assert n>=4 and len(misses)>=2
line()
line('The two-scale control used the reference camera module. Its map alone must account for the gap. The table gives all regime errors, with the miss list computed against the individual regime limits.')
line()
line('|Regime|Center|Angle|Surface|Overlay|Stretch|Misses|')
line('|---|---:|---:|---:|---:|---:|---|')
for i,r in enumerate(ctrl[-1]['rows']):
    line(f'|{i}|'+fmt(r)+'|'+', '.join(failed(r,limits[1]))+'|')
line()
line('Logs in final-runs include all individual scores, measured cgroup peaks and rewards. Use ./launch oracle, ./launch oracle $(cat final-runs/fresh.seed) or ./launch with the name of a control after building the prescribed image. The image is disposable. No network or GPU slot is used.')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
            real_system_mechanisms=['Causal motion-gated SE(3) endoscope tracking','Stereo lifting with disparity drift','Sparse Gaussian center deformation','Hidden tissue reprojection and local edge stretch'],
            wrong_controls_failed=len(ctrl),strong_baseline_failed_regimes=n)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
