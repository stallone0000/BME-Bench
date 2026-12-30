import json, pathlib
from pathlib import Path
import ast,re
here=Path(__file__).resolve().parent
task=here.parents[1]/'tasks'/here.name
src=(task/'tests/verify.py').read_text()
mean,cap,exp=[ast.literal_eval(re.search('^'+k+r' = np.array\((.*)\)',src,re.M)[1]) for k in ['MEAN','CAP','EXPOSURE_CAP']]
def load(n):
    p=here/'runs'/('audit-'+n)
    r=json.loads((p/'results.json').read_text())
    r['reward']=(p/'reward.txt').read_text().strip()
    r['mem']=int((p/'memory.bytes').read_text())/1048576
    r['cpu']=int((p/'cpu.stat').read_text().split()[1])/1e6
    assert len(r['cases'])==12
    assert r['passed']==(r['reward']=='1.0')
    assert r['mem']<3072
    return r
names=['dev1','dev2','fresh1','fresh2']
dev,dev2,fresh,fresh2=results=[load(n) for n in names]
for a,b in [(dev,dev2),(fresh,fresh2)]:
    assert a['mean']==b['mean'] and a['cases']==b['cases']
    assert a['passed'] and b['passed']
limits=[]
def value(v):return f'{v:.8f}'
def head(x):return f'{(1-x)*100:.2f}%'
def vec(cols):return ' | '.join(map(value,cols))
def row(cells):
    return '| '+' | '.join(map(str,cells))+' |\n'
report=(here/'design.md').read_text()
report+='''The final calibration keeps all five absolute per-regime and pooled ceilings and also applies an exposure-adjusted upper bound. Q is the Frobenius norm of the masked time-response operator divided by the square root of the total measured slot count including invalid slots. Strong observations should not be allowed the same error as a heavily mixed or incomplete study. This extra guard only tightens. It was added after the initial holdout had excess slack in local tracking and volume. The fitter and phantom distribution remained fixed during that tightening. The untouched holdout already passed the initial thresholds. No holdout labels or per-case constants are used by the solver.

## Determinism and resources

Two successive fresh containers per suite, no GPU. Run labels use development seed 194350 and independent stress seed 3788756796. Repeated runs produced exactly equal metric vectors, per-case gate decisions, sampled determinant extrema and normalized native discrepancies. CPU seconds cover the whole cgroup, wall seconds cover the complete Python verifier including compilation and independent reconstruction. Peak includes the entire container. Private audit runs limited each container to two of the faster ARM cores using `BENCH_CPUS` in `check` (5,6 for dev, 15,16 for holdout, 8,9 for controls). No CPU pinning is required by the task.

| Run | Reward | Wall s | CPU s | Peak MiB | 600 s / wall |
| --- | ---: | ---: | ---: | ---: | ---: |
'''
for n,r in zip(names,results):
    report+=row([n,r['reward'],round(r['seconds'],3),round(r['cpu'],3),round(r['mem'],2),f"{600/r['seconds']:.2f}×"])
report+='''
The machine was shared. In an earlier unpinned calibration run one of the holdout repeats took 140.88 s during contention. There is no latency-based ranking. The internal 580 s watchdog is a termination guard.

## Quantitative gates

Headroom is 100 × (1 − error / limit). Pooled errors average the twelve case RMS values. Worst-case headroom uses the maximum ratio across cases of the error to the tighter of the absolute and exposure-dependent ceilings. A smaller absolute error can therefore be binding in a better observed case.

| Metric | Mean cap | Dev mean | Margin | Fresh mean | Margin | Absolute cap | Q-weighted cap | Dev worst margin | Fresh worst margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''
labels=['U (mm)','F','J','Clean volume','Velocity (mm/s)']
for i,label in enumerate(labels):
    margins=[]
    stats=[]
    for r in (dev,fresh):
        m=r['mean'][i]
        u=m/mean[i]
        b=max(x['metrics'][i]/x['limit'][i] for x in r['cases'])
        print(label,head(u),head(b))
        assert .76<=u<=.85 and .76<=b<=.85
        stats.extend([value(m),head(u)])
        margins.append(head(b))
    report+=row([label,mean[i],*stats,cap[i],exp[i],*margins])
report+='''
### Hard gates

| Suite | Schema and anchors | Compiled forward and adjoint | Max normalized error (limit 1e-8) | J range (allowed 0.40–1.60) | Folds | Per-case failures |
| --- | --- | --- | --- | --- | --- | --- |
'''
for name,r in [('Dev',dev),('Fresh',fresh)]:
    cases=r['cases']
    report+=row([name,'12/12',sum(x['native'] for x in cases),f"{max(x['err'] for x in cases):.4g}",f"{min(x['jmin'] for x in cases):.6f}–{max(x['jmax'] for x in cases):.6f}",0,sum(bool(x['miss']) for x in cases)])
report+='''
These binary checks enforce validity and sampled orientation. All 84 states per suite pass. No off-grid orientation guarantee is inferred.

## Mechanical discrimination

| Control | Reward | Native pass /12 | Safe /12 | Pooled U | F | J | Image | Velocity | Axes missed (pooled) | Cases missing ≥2 caps |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
'''
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','ghost_aware_joint']
for n in controls:
    r=load(n)
    cases=r['cases']
    count=sum(len(x['miss'])>=2 for x in cases)
    missed=sum(x>y for x,y in zip(r['mean'],mean))
    assert not r['passed']
    if n=='strong_competent_baseline':
        assert count>=4 and missed>=2
        strong=r
        num=count
    report+=row([n,r['reward'],sum(x['native'] for x in cases),sum(x['safe'] for x in cases),vec(r['mean']),missed,count])
report+='''
The ghost-aware variant is a near-oracle ablation. It clears four pooled limits but misses velocity in 11 of 12 regimes and also misses tracking and image quality in regime 9. This isolates the added value of estimating shared motion timing.

### Regime audit

Case numbers are zero-based. U, F, J, I and V denote tracking, width, local volume ratio, reconstruction and velocity. Letters identify each individual ceiling exceeded by the strong joint control. The columns are the oracle errors on the development suite. The two repeated suites and full-precision per-control results are recorded under `runs/audit-*/results.json`.

| ID | Dominant challenge | Q | U | F | J | I | V | Strong misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
'''
cases=['Moderate contraction','Dilated wall geometry, weak shortening','Small cavity, thick wall','Focal hypokinesia','Reverse twist','Regional phase delay','Long-axis excursion and breathing','Temporal spill','Packet loss','Low SNR','Bursty contamination','Combined deficit, delay and drift']
for j,(x,y) in enumerate(zip(dev['cases'],strong['cases'])):
    report+=row([j,cases[j],round(x['exposure'],5),vec(x['metrics']),''.join('UFJIV'[i] for i in y['miss'])])
(here/'A-REPORT.md').write_text(report)
print(report[report.index('## Determinism'):])
assert all(r['seconds']<=120 and r['seconds']*4<580 for r in results)
spec=json.loads((here/'seed_spec.json').read_text())
status=dict(status="ready_for_b",task_id=spec['task_id'],subdomain=spec['subdomain'],
    stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],
    real_system_mechanisms=[
       "Anisotropic physical-space volume rendering and native reverse derivatives",
       "ED-referenced myocardial displacement and time-varying principal widths",
       "Shared contrast estimation with slice exposure, ghost and dropout correction",
       "Material velocity and local deformation determinant validation"],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=num)
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
