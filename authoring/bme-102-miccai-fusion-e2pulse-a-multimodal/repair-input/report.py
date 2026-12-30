from pathlib import Path
import json,re,hashlib
base=Path(__file__).resolve().parent
task=base.parents[1]/'tasks'/base.name
def read(name):
    text=(base/'checks'/f'{name}.log').read_text()
    result=json.JSONDecoder().raw_decode(text[text.index('{'):])[0]
    result.update(reward=re.search('reward=(.*)',text)[1],
                  time=float(re.search(r'real\s+0m([.0-9]+)s',text)[1]),
                  mem=int(re.search('peak_bytes=(.*)',text)[1]))
    return result
def metrics(run):
    return {x['name']:x for x in run['cases'] if 'limit' in x}
def failed(run,group):
    return [x['name'][len(group)+1:] for x in metrics(run).values() if x['family']==group and not x['pass']]
runs=['oracle1','oracle2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','independent_strong','joint_smooth']
results={k:read(k) for k in runs}
a,b=list(results.values())[:2]
assert a['cases'][1:]==b['cases'][1:]
assert read('before')['counts']['pass']==140
assert (base/'b-controls/strong.py').read_bytes()==(base/'a-controls/independent_strong/recovery.py').read_bytes()
groups=list(a['families'])[1:-1]
axes=[k[7:] for k in metrics(a) if k.startswith('pooled_')]
assert len(groups)==12 and len(axes)==6
lines=[]
put=lines.append
put("""# Role A repair verification

The original independent control reproduced 140/140 in the pre-repair image (checks/before.log). Its implementation in a-controls/independent_strong/recovery.py is byte-identical to b-controls/strong.py. The pre-repair B report describes the previous release.

## Physical workload

The 60 independent simulated contact waveforms retain the 12 groups below, five acquisitions apiece. They cover rate, respiration, amplitude alternation, motion, flicker, modality loss, simultaneous loss and reversing delay. The repaired generator varies notch depth and location within a record. In both cameras, local motion now projects onto the pulse sensitivity across a group of channels, overlapping ordinary motion, noise and bursts. Shared transport interruptions have jittered onset and unequal recovery times. They remove simultaneous evidence for portions of a beat. Separate random streams keep ordinary noise, motion and dropout reproducible. No control output selects records. Every record participates in both means, with no alignment or discarded samples.

The reference jointly fits spatial nuisance fields with robust weighting, tests competing spatial consensus sets and estimates persistent corruption. It profiles a sparse differential and optical measurement solve through a piecewise linear clock update. A subsample beat template constrains missing waveform and slope information. These operations use sensor measurements alone. The previous oracle, weights and both original strong implementations were retained. The data change alone cost the independent control 15 checks under the old limits. The new error budgets are calibrated on the new workload.

## Execution path

The worker calls the two edited methods in the original dataset and generator classes. It has no contact target. The judge checks the two edits, frozen method trees, decoder and parameter hashes, then reconstructs from submitted traces with its own copy. The inference path runs upstream window normalization, two convolutional encoders, channel excitation, residual self-attention, projection and three paired skip stages. The 102,578-parameter reduced graph uses a fixed synthetic calibration. No training or patient data are required. See PROVENANCE.md for scope.

The branch ablation ran on the same 60 records using ablate.sh. From checks/ablation.log

```
"""+(base/'checks/ablation.log').read_text().strip()+"""
```

All three interventions exceed the 0.091 pooled waveform ceiling. The last value measures the RMS change from disabling attention. The standalone estimator also ran directly and produced finite vectors of lengths 960 and 5 (checks/bypass_cli.log). It leaves both required methods untouched.

## Docker results

Build environment/ as bmebench-a-"""+base.name+""":dev. Run ./check.sh """+' '.join(runs)+""". Each container uses --rm, disabled networking, two CPU cores and a 2800 MiB cgroup cap on ARM64. The imaging base suffices on CPU with no GPU slot or VRAM. Logs include the actual verifier output and cgroup memory. An interface rejection short-circuits the run. Otherwise there are two interface checks, 60 integrity checks and 78 quantitative checks.

| Run | Passed | Failed | Reward | Failed regimes | Regimes failing ≥2 axes | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for i,(name,r) in enumerate(results.items()):
    c=r['counts']
    assert r['reward']==('1.0' if i<2 else '0.0')
    assert r['mem']<3*2**30 and r['time']<=120
    n=sum(bool(failed(r,g)) for g in groups)
    m=sum(len(failed(r,g))>=2 for g in groups)
    if i>=5: assert m>=4
    if not metrics(r): n=m='—'
    put(f"| {name} | {c['pass']} | {c['fail']} | {r['reward']} | {n} | {m} | {r['time']} | {r['mem']} |")
put(f"""
All 139 checks after execution, including record errors and exact replay, match between oracle runs. The 600 s timeout is {600/max(a['time'],b['time']):.1f} times the slower run. Process-group RSS is sampled, so the memory column uses the container high-water mark. The worker runs unprivileged. Filesystem separation assumes compliance with the documented process and verifier access restrictions.

* nop and standalone_bypass fail the required method edits.
* decoupled_or_static fits least squares, interpolates gaps and averages filtered signals with zero shift.
* strong_competent_baseline fits robust Huber and Tukey weights, registers derivatives with bounded Powell optimization and solves a sparse exposure and difference model with a third-difference prior.
* independent_strong uses Cauchy weights, bounded soft-L1 multiscale registration and an iteratively reweighted sparse waveform fit.
* joint_smooth combines the latter spatial estimator with the reference simultaneous clock and smooth waveform solve, omitting beat templates.

## Oracle headroom

Percentages use 100 × (1 − error / limit) with unrounded inputs. The regime column uses the largest group mean on each axis. Time errors are in ms.

| Axis | Pooled | Limit | Margin | Worst group | Worst mean | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|""")
for axis in axes:
    p=metrics(a)['pooled_'+axis]
    w=max((metrics(a)[g+'_'+axis] for g in groups),key=lambda x:x['value'])
    def margin(v):
        h=100*(1-v['value']/v['limit'])
        assert 15<=h<=24
        return f"{v['value']:.8f} | {v['limit']} | {h:.2f}%"
    put(f"| {axis} | {margin(p)} | {w['family']} | {margin(w)} |")
put("""
| Per-record constraint | Worst | Limit | Margin |
|---|---:|---:|---:|""")
for i,(name,limit) in enumerate([('absolute pulse',3.10),('absolute step',.76),('peak count discrepancy',1)]):
    x=max(c['integrity'][i] for c in a['cases'] if 'integrity' in c)
    put(f"| {name} | {x:.8f} | {limit} | {100*(1-x/limit):.2f}% |")
put("""
The count cap is discrete, with one peak to spare. Offset range, finite shapes, exact replay and source integrity are hard pass conditions. Offsets can reach the allowed endpoints. They have no percentage tolerance.

## Pooled control errors

| Run | """+' | '.join(axes)+""" |
|---|---:|---:|---:|---:|---:|---:|""")
for name in runs[4:]:
    put('| '+name+' | '+' | '.join("%.8f"%metrics(results[name])['pooled_'+k]['value'] for k in axes)+' |')
put("""
## Failed quantitative checks by group

| Group | Static | Strong | Independent | Joint smooth |
|---|---|---|---|---|""")
for g in groups+['pooled']:
    put('| '+g+' | '+' | '.join(', '.join(failed(results[name],g)) or '—' for name in runs[4:])+' |')
put("""
Record integrity failures are included in the run totals. Individual record and group values are in checks/<run>.log. Public digests are in PUBLIC-HANDOFF.md. The test and solution hashes below identify this repair for independent retesting.

```""")
for folder in ['tests','solution']:
    for f in sorted((task/folder).glob('*')):
        put(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(task)))
put('```')
(base/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
seed=json.loads((base/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=base.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['signed wrist events and exposure-integrated facial color sensing','spatially coherent motion and asynchronous recovery after shared outages','joint waveform reconstruction and varying cross-site registration','dual encoders, channel excitation, attention and skip decoding','beat timing, rebound contrast and spectral morphology'],wrong_controls_failed=len(runs)-2,strong_baseline_failed_regimes=sum(bool(failed(results['strong_competent_baseline'],g)) for g in groups))
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
