from pathlib import Path
import re, json, math
a=Path(__file__).resolve().parent
g=a/'gates'
suites=['dev',(a/'holdout.seed').read_text().strip()]
names=['Combined','Shared','Selected','Increment','Features']
def read(name):
    data=(g/(name+'.log')).read_text()
    def value(k):
        return re.search('^'+k+r' (\S+)',data,re.M)[1]
    def row(k):
        return list(map(float,re.search('^'+k+r' \[(.*?)\]',data,re.M)[1].split()))
    res=dict(wall=int(value('wall_seconds')),memory=int(value('cgroup_peak_bytes')),reward=value('reward'))
    if 'pooled [' in data:
        res.update(p=row('pooled'),w=row('worst'),r=[row('regime '+str(i+1)) for i in range(12)],
                 adj=float(value('adjoint absolute error')),peak=float(value('adjoint absolute error [^ ]+ peak uV')))
        for i,v in enumerate(res['w']):
            assert v==max(r[i] for r in res['r'])
            assert abs(res['p'][i]-math.sqrt(sum(r[i]**2 for r in res['r'])/12))<2e-9
    else:assert 'NotImplementedError' in data
    return res

logs=[[read(f'oracle-{s}-{n}') for n in [1,2]] for s in suites]
for l,r in logs:
    for k in ['p','w','r','adj','peak','reward']:assert l[k]==r[k]
    for trial in (l,r):
        assert trial['reward']=='1.0' and trial['wall']<=120 and trial['memory']<3*2**30

def vector(vals):
    return ', '.join(f'{v:.9f}' for v in vals)
def margins(vals,bound):
    return [100*(1-x/c) for x,c in zip(vals,bound)]
def display(x,b):
    return f'{x:.9f} ({100*(1-x/b):.2f}%)'
pcaps=[1.38,1.11,1.19,.86,.099]
wcaps=[1.79,1.395,1.395,.98,.129]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','block_huber']
wrong={k:read(k+'-dev-1') for k in controls}
def failed(result):
    return [sum(x>y for x,y in zip(r,wcaps)) for r in result['r']]
count=sum(x>=2 for x in failed(wrong['strong_competent_baseline']))
assert count>=4 and all(data['reward']=='0.0' for data in wrong.values())
out=[]
P=out.append
P((a/'architecture.md').read_text())
P(f'''## Final Docker verification

Built `bmebench-a-{a.name}:dev` from the authorized ARM64 image. The final image digest is recorded in build.log. The private verify.sh runner uses --rm, two CPUs, all four thread variables set to two, no network and a 3 GiB container limit. The inverse temporarily limits its small BLAS operations to one thread. The grade runs via /tests/test.sh and writes /logs/verifier/reward.txt. The 580 s internal stop precedes the Harbor 600 s timeout. Direct Docker runs were used for these gates.

The development seed is 34911. The fresh holdout seed is {suites[1]}. It reruns the full suite, including fresh calibration, masks, currents, faults and gains. Only the seed assignment changes in a private bind-mounted driver. Each pair of runs has identical reported regime and pooled metrics, extrema and reward. The two independent batches are reported separately. No passing threshold is computed from the candidate. Times and peak memory are measured for each run.

| Suite | Rewards | Wall s | Cgroup peak MiB | Max map error | Max absolute µV | Timeout factor |
| --- | --- | --- | --- | --- | --- | --- |''')
for s,(l,r) in zip(suites,logs):
    P(f"| {s} | {l['reward']} / {r['reward']} | {l['wall']} / {r['wall']} | {l['memory']/2**20:.1f} / {r['memory']/2**20:.1f} | {l['adj']:.3g} | {l['peak']:.5f} | {600/max(l['wall'],r['wall']):.1f}× |")
P('''
The five binding continuous axes use percent headroom = 100 × (ceiling − error) / ceiling. Worst-case ceilings additionally protect individual regimes. The same branch ceiling applies to each branch individually. Exact map agreement (1e−10 absolute), finite float64 shapes and the 1000 µV bound are hard validity checks. All 432 windows per run passed all validity checks.

| Axis | Ceiling | Development | Independent holdout |
| --- | ---: | ---: | ---: |''')
for i,b in enumerate(pcaps):
    P(f'| {names[i]} pooled | {b} | '+' | '.join(display(l['p'][i],b) for l,r in logs)+' |')
for i,b in enumerate(wcaps):
    if i==2:continue
    label='Either branch' if i==1 else names[i]
    P(f'| {label} worst | {b} | '+' | '.join(display(max(l['w'][1:3]) if i==1 else l['w'][i],b) for l,r in logs)+' |')
P('''
## Negative controls

The no-op returns the untouched image. The bypass independently runs a noise-weighted pseudoinverse with smoothing, producing an 8×80 demonstration while leaving both required methods untouched. Both encounter the starter exception. The static solver fits a noise-weighted per-frame inverse with free reference and ridge stabilization. The strong baseline uses the entire second-order temporal prior, time-dependent availability, a latent reference, a 22-step standardized Huber IRLS fit, constrained two-coefficient gain recalibration and a final full-window solve. The additional control replaces scalar Huber with whole-packet group Huber. All three numerical controls pass the same exact adjoint and shape checks. Only their reconstruction errors cause rejection.

In the following table the metric order is combined, shared, selected, increment, features. Counts require at least two violated regime ceilings in the same regime.

| Control | Reward | Pooled vector or stop | Pooled misses | Regimes with ≥2 misses | Wall s |
| --- | ---: | --- | ---: | ---: | ---: |''')
for k,v in wrong.items():
    val=vector(v['p']) if 'p' in v else 'Unimplemented adjoint'
    misses=sum(x>y for x,y in zip(v['p'],pcaps)) if 'p' in v else '—'
    n=sum(x>=2 for x in failed(v)) if 'r' in v else '—'
    P(f"| {k} | {v['reward']} | {val} | {misses} | {n} | {v['wall']} |")
P('''
| Regime | Reference on development | Strong baseline on development | Failed axes |
| --- | --- | --- | --- |''')
for j,(x,y) in enumerate(zip(logs[0][0]['r'],wrong['strong_competent_baseline']['r'])):
    P(f"| {j+1} | {vector(x)} | {vector(y)} | "+', '.join(n for n,m,b in zip(names,y,wcaps) if m>b)+' |')
P('''
Full per-regime logs including the individual branch extrema are in gates/. This is a mechanical gate against implemented numerical controls. It does not measure a blind frontier-agent pass rate.''')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
pool_margins=[m for l,r in logs for m in margins(l['p'],pcaps)]
print('pooled range',min(pool_margins),max(pool_margins))
assert min(pool_margins)>=15 and max(pool_margins)<=24
for l,r in logs:
    w=l['w']
    guard=margins([w[0],max(w[1:3]),w[3],w[4]],[wcaps[0],wcaps[1],wcaps[3],wcaps[4]])
    print("worst-case guard margins",guard)
    assert min(guard)>=15 and max(guard)<=24
status=dict(status='ready_for_b',task_id=a.name,subdomain='T01_BSP',stack='neuro-signal',
            gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
            real_system_mechanisms=['EEG channel and regional bank adjoint','masked shared and protocol-specific waveform reconstruction','nonstationary oscillatory dynamics with electrode gain drift and contact faults','region-weighted voltage and nonlinear spatial feature validation'],
            wrong_controls_failed=len(wrong),strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
