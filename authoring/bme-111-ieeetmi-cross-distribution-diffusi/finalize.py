import hashlib, json, re, ast, tomllib
from pathlib import Path
seed=json.loads(Path('seed_spec.json').read_text())
t=Path('../../tasks')/seed['task_id']
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,body):
    Path(name).write_text(body.rstrip()+'\n')
public=sorted([t/'instruction.md',t/'task.toml']+[f for f in (t/'environment').rglob('*') if f.is_file()])
files=[p for p in t.rglob('*') if p.is_file()]
for p in files:
    assert not p.is_symlink() and p.suffix not in ['.gz','.zip','.pyc']
    bad=rb'github|gitlab|arxiv|biorxiv|10\.1109|ieee|\btmi\b|\bcdpir\b|haodong|shuo han|haiyang|yu shi|changsheng|jianjia|weiwen|hengyong|cross-distribution diffusion|labdata|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun'
    assert not re.search(bad,p.read_bytes(),re.I),p
    if p.suffix=='.py': ast.parse(p.read_text())
assert (t/'environment/prior.npy').read_bytes()==Path('scale/prior.npy').read_bytes()
cfg=tomllib.loads((t/'task.toml').read_text())
assert cfg['environment']['gpus']==0 and cfg['verifier']==dict(timeout_sec=600.)
assert len(list(t.rglob('*.npy')))==1
save('PUBLIC-HANDOFF.md',"""# Public handoff

SHA-256 over each public file, relative to task root. All public files reviewed for anonymous presentation. Zero matches for source citation, source links, author names, private account, group, host and paths, or restricted mirror strings. The full task tree passed the same byte scan. The only binary is a raw NPY weight vector with no archive or path metadata. No clinical images or hidden fixtures in the build context.

```text
"""+''.join(f'{digest(p)}  {p.relative_to(t)}\n' for p in public)+'```')
axes=['Attenuation','Edge','Section change','Drift','Stripe','Projection']
contract=(t/'environment/CONTRACT.md').read_text()
grade=(t/'tests/grade.py').read_text()
pool,cap=[ast.literal_eval(re.search('^'+v+r' = np.array\((.*)\)',grade,re.M)[1]) for v in ['POOL','CAP']]
for name,m,b in zip(axes,pool,cap):
    assert f'| {m} | {b} |' in next(x for x in contract.splitlines() if x.startswith('| '+name+' |'))
def logs(k):
    return Path(k+'.log').read_text()
def row(k,label):
    return [float(v) for v in re.search('^'+label+' (.*)',logs(k),re.M)[1].split()]
def cases(k):
    return [[float(v) for v in x.split()[2:8]] for x in logs(k).splitlines() if x.startswith('case ')]
def fmt(vals):
    return ' | '.join(f'{v:.7f}' for v in vals)
def violations(vals,threshold):
    return [a for a,v,b in zip(axes,vals,threshold) if v>b]
def seconds(k):
    return row(k,'elapsed_ns')[0]/1e9
def mem(k):
    return row(k,'memory_bytes')[0]/2**20
strong='strong_competent_baseline'
static='decoupled_or_static'
keys=['nop','standalone_bypass',static,strong,'oracle1','oracle2']
assert cases('oracle1')==cases('oracle2') and len(cases('oracle1'))==12
for k in keys:
    assert row(k,'reward')==[float(k.startswith('oracle'))]
    assert mem(k)<3072
assert max(seconds(k) for k in keys[-2:])<120
failed=[violations(v,cap) for v in cases(strong)]
multi=sum(len(v)>=2 for v in failed)
assert multi>=4
assert len(violations(row(strong,'mean'),pool))>=2
report=Path('report-base.md').read_text()
report+='\n## Final image and binary gates\n\nImage `'+Path('image-id.txt').read_text().strip()+'`. Each row is a new offline ARM64 Docker container. Elapsed time covers test.sh through reward generation. The peak is the whole cgroup including the model, grader and reconstruction worker.\n\n'
report+='| Run | Reward | Seconds | Peak MiB | Pooled failures or rejection | Cases over any limit | Cases over at least two |\n|---|---:|---:|---:|---|---:|---:|\n'
for k in keys:
    if cases(k):
        assert len(cases(k))==12
        fail=[violations(v,cap) for v in cases(k)]
        result=', '.join(violations(row(k,'mean'),pool)) or 'none'
        cnt=sum(bool(v) for v in fail)
        many=sum(len(v)>=2 for v in fail)
    else:
        assert 'Invalid response forward' in logs(k)
        result='first forward probe'
        cnt=many='—'
    report+=f"| {k} | {row(k,'reward')[0]:.1f} | {seconds(k):.3f} | {mem(k):.1f} | {result} | {cnt} | {many} |\n"
report+=f"\nBoth oracle runs returned identical unrounded scores for every scan and axis. Timeout factor {600/max(seconds(k) for k in keys[-2:]):.1f}× using the slower run. The verifier checks each stage for numeric shapes, finite values, support, physical bounds and locked views. All 48 pairs of operator probes passed in each clean run. These are pass/fail invariants with no tunable slack.\n"
report+="""
## Measured margins

Headroom is 100 × (ceiling − measured) / ceiling. The final columns also give the increase relative to measured error. Unrounded values determine the verdict.

| Axis | Mean | Limit | Headroom | Worst | Cap | Headroom | Increase mean / max |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for name,m,b,f,g in zip(axes,row('oracle1','mean'),row('oracle1','max'),pool,cap):
    assert all(.15<(1-v/c)<.24 and .15<c/v-1<.24 for v,c in [(m,f),(b,g)])
    report+=f'| {name} | {m:.8f} | {f} | {100*(1-m/f):.2f}% | {b:.8f} | {g} | {100*(1-b/g):.2f}% | {100*(f/m-1):.2f}% / {100*(g/b-1):.2f}% |\n'
report+='\n## Numerical controls\n\n| Run | '+' | '.join(axes)+' |\n|---|'+ '---:|'*6+'\n'
for k in keys[2:5]:
    for key in ['mean','max']:
        report+=f'| {k} {key} | {fmt(row(k,key))} |\n'
report+='\n## Regimes and strong control\n\nEach row gives anatomy, side, views per slice, in-plane spread, nominal noise, drift scale, channel scale, impulse probability, dropout probability and section change scale from the private generator. The last column lists failed individual ceilings.\n\n'
report+='| # | Phantom | N | V | h | Noise | Drift | Stripe | Spike | Drop | Change | Failures |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n'
casespec=ast.literal_eval((t/'tests/scans.py').read_text().split('SCANS = ')[1].split('\n\n')[0])
for i,(scene,fail) in enumerate(zip(casespec,failed)):
    report+='| '+str(i)+' | '+' | '.join(map(str,scene[:3]+scene[5:]))+' | '+(', '.join(fail) or 'none')+' |\n'
report+=f'\nThe strong control exceeded two or more individual limits in {multi} regimes. Full precision logs for each run accompany this report.\n'
save('A-REPORT.md',report)
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Sparse fan-beam projection and calibrated transpose','Conditional and null velocity inference with score conversion','Alternating prior and paired-slice data consistency','Joint detector drift and fixed channel offset estimation'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
save('A-STATUS.json',json.dumps(status,indent=2))
