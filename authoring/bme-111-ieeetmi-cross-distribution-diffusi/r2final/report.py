from pathlib import Path
from collections import Counter
import hashlib,json,statistics,sys
root=Path.cwd().parent
t=root.parents[1]/'tasks'/root.name
spec=json.loads((root/'seed_spec.json').read_text())
seed=int(Path('fresh-seed').read_text())
blind=int(Path('blind-seed').read_text())
oracles=['dev1','dev2','fresh1','fresh2','unseen1','unseen2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','tv_feedback']
axes=['attenuation','temporal','section','calibration','projection']
def read(run):
    p=Path(run)/'verifier'
    r=json.loads((p/'results.json').read_text())
    cs=r['cases']
    w=float((p/'reward.txt').read_text())
    assert len(cs)==356 and r['counts']['total']==356
    assert sum(x['pass'] for x in cs)==r['counts']['pass']
    assert cs[-1]['pass'] and cs[-2]['name']=='complete'
    assert w==float(all(x['pass'] for x in cs))==float(run in oracles)
    assert len([c for c in cs if c['family'] in ('A','AT')])==192
    assert len([c for c in cs if c['family']=='bounds'])==96
    log=Path(run,'run.log').read_text().splitlines()
    assert float(log[-1])==w and int(log[-2])<3*2**30 and cs[-1]['peak_bytes']<3*2**30
    return cs
runs={r:read(r) for r in oracles+controls}
for a,b in zip(oracles[::2],oracles[1::2]):
    assert runs[a][:-1]==runs[b][:-1]
def scores(cs,key):
    vals=[x for x in cs if x['name'].endswith('/'+key)]
    pool=next(x for x in cs if x['name']==key)
    assert len(vals)==12 and abs(pool['value']-statistics.mean(x['value'] for x in vals))<1e-14
    return pool,max(vals,key=lambda x:x['value'])
def margin(c):return 100*(1-c['value']/c['limit'])
def failed(cs):
    fail=[x for x in cs if 'value' in x and not x['pass']]
    return ({x['family'] for x in fail if x['family']!='pooled'},[x['name'] for x in fail if x['family']=='pooled'],Counter(x['name'].rsplit('/',1)[0] for x in fail if x['family']!='pooled'))
out=[Path('head.md').read_text()]
add=out.append
add(f"""
## Docker evidence

The seed base is 603710 for the frozen suite, {seed} for a stress replay and {blind} for a new draw after solver selection. The stress replay substitutes the base in a disposable copy of scans.py, retaining family, anatomy, noise, coverage and conditioning rules. All other checks are identical. Each pair matched exactly on the first 355 records, including all 192 probe errors and all 65 numerical scores. The resource record varies by run. RSS samples count shared mappings more than once and can miss short peaks. Each run also has a 3 GiB cgroup limit with swap disabled. The CPU-only image uses the authorized arm64 imaging base. No GPU slot or network is used.

| Run | Reward | Passed / 356 | Failed groups / 4 | Exams failing ≥2 axes / 12 | Failed pooled axes | Seconds | Peak sampled RSS MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---|---:|---:|---:|""")
for run,cs in runs.items():
    fam,pool,exams=failed(cs)
    mem=int(Path(run,'run.log').read_text().splitlines()[-2])
    add(f"| {run} | {float(all(c['pass'] for c in cs))} | {sum(c['pass'] for c in cs)} | {len(fam)} | {sum(n>=2 for n in exams.values())} | {', '.join(pool) or 'none'} | {cs[-1]['seconds']:.2f} | {cs[-1]['peak_bytes']/2**20:.1f} | {mem/2**20:.1f} |")
add("""
The starter is untouched for nop. The standalone control runs a damped sparse inversion outside the editable modules and leaves the workflow unchanged. The static control uses normalized iterative reconstruction with a fixed encoder and a valid adjoint. The independent strong control is byte-identical to B’s bounded robust L-BFGS-B solver, including spectral conversion, causal convolution and its transpose, TV across the image and sections, temporal and channel sharing and prior correction. The additional TV control uses the local prior correction, nonlinear physics and an increased iteration budget with smooth TV. All control sources are under a-controls/r2.

## Numerical comparison

Headroom is 100 × (1 − measured / ceiling). Worst means the largest of all 12 examination errors, equivalently the largest family maximum. The pooled row uses the arithmetic mean. The strong column uses B’s solver on the frozen suite. Every ceiling was tightened from B’s original values.

| Error | Statistic | Limit | Dev | Margin | Replay | Margin | Blind | Margin | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
margins=[]
for axis in axes:
    for idx,stat in enumerate(['mean','worst']):
        a,b,c=[scores(runs[run],axis)[idx] for run in ('dev1','fresh1','strong_competent_baseline')]
        assert a['limit']==b['limit']==c['limit']
        h=scores(runs['unseen1'],axis)[idx]
        margins.extend([margin(a),margin(b),margin(h)])
        add(f"| {axis} | {stat} | {a['limit']:.7g} | {a['value']:.10g} | {margin(a):.3f}% | {b['value']:.10g} | {margin(b):.3f}% | {h['value']:.10g} | {margin(h):.3f}% | {c['value']:.10g} |")
add('\n## Per-examination results\n\n| Suite | Examination | Attenuation | Temporal | Section | Calibration | Projection |\n|---|---|---:|---:|---:|---:|---:|')
for run in ('dev1','fresh1','unseen1','strong_competent_baseline','tv_feedback'):
    d={c['name']:c['value'] for c in runs[run] if 'value' in c}
    for name in d:
        if not name.endswith('/attenuation'):continue
        k=name.rsplit('/',1)[0]
        add('| '+run+' | '+k+' | '+' | '.join(format(d[k+'/'+a],'.9g') for a in axes)+' |')
maxerr=max(x['error'] for r in oracles for x in runs[r] if x['family'] in ('A','AT'))
maxt=max(runs[r][-1]['seconds'] for r in oracles)
add(f"""
## Discrete gates and reproducibility

All oracle runs passed integrity, 96 stage checks (finite real outputs, dimensions, image bounds, support, drift, locks, offsets, token and guidance), 96 forward and 96 transpose probes, 60 individual scores, five pooled scores, worker completion and resources. The largest probe deviation was {maxerr:.4g} against 1e−7. There is no fractional score for discrete checks. The longest of the six verifier measurements was {maxt:.2f} s, giving {600/maxt:.2f}× against 600 s.

In r2final, freeze.sha256 covers the final task tree. Each run directory contains run.log and verifier/results.json with the case-level evidence and verifier/reward.txt. Use bash gate.sh to build, bash pair.sh dev and bash pair.sh fresh and bash pair.sh unseen for the pairs, and bash controls.sh nop standalone_bypass decoupled_or_static strong_competent_baseline tv_feedback for controls. The paired draws test repeatability under this phantom distribution. The experiment does not establish a bound for all possible registered anatomy or hardware.
""")
add(Path('native.md').read_text())
Path('report.md').write_text('\n'.join(out))
print('\n'.join(out[1:19]))
print(min(margins),max(margins))
if '--publish' not in sys.argv:sys.exit()
assert min(margins)>=15 and max(margins)<=24 and maxt<=120 and 600/maxt>=4
assert min(margins[2::3])>=18
fam,pool,exams=failed(runs['strong_competent_baseline'])
assert len(fam)==4 and len(pool)>=2 and sum(n>=2 for n in exams.values())>=4
status=json.loads(Path('old-status.json').read_text())
for k in ['earlier_stress_replay','concurrent_fresh_sec','sequential_oracle_max_sec']:status.pop(k,None)
status.update(native_harbor_version='0.28.0',native_oracle_reward=1.0,
              blind_headroom_pct=[min(margins[2::3]),max(margins[2::3])],
              dev_headroom_pct=[min(margins[::3]),max(margins[::3])],
              peak_sampled_rss_bytes=max(runs[r][-1]['peak_bytes'] for r in oracles),
              round=2,dev_seed=603710,replay_seed=seed,validation_seed=blind,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(fam),strong_baseline_failed_pooled_axes=len(pool),verifier_cases=356,rewards={r:float(all(c['pass'] for c in cs)) for r,cs in runs.items()},oracle_max_sec=maxt,task_timeout_multiple=600/maxt,binding_headroom_pct=[min(margins),max(margins)],receipts='r2final/')
(root/'A-REPORT.md').write_text(Path('report.md').read_text())
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
