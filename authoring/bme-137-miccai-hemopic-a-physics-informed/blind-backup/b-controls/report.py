from pathlib import Path
import json,datetime
here=Path(__file__).resolve().parent
a=here.parent
def read(p): return json.loads(p.read_text())
def native(agent):
    job=Path('synth/b-verify-jobs')/(a.name+'-'+agent)
    trial=next(job.glob('*/result.json'))
    t=read(trial)
    assert t['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    times=t['verifier']
    sec=(datetime.datetime.fromisoformat(times['finished_at'].replace('Z','+00:00'))-datetime.datetime.fromisoformat(times['started_at'].replace('Z','+00:00'))).total_seconds()
    return row(agent,trial.parent/'verifier',sec)
def row(name,path,seconds=None):
    r=read(path/'results.json')
    c=r['counts']
    reward=(path/'reward.txt').read_text().strip()
    assert reward=='0.0'
    print(f"| {name} | {reward} | {c['pass']} | {c['fail']} | {seconds or r['seconds']:.6f} | {r['peak_rss_bytes']} |")
    return {(x['regime'],x['family']):x for x in r['cases'] if 'limit' in x}
print("""# Role B independent verification

**Needs Role A repair.** The oracle failed three limits in the two protocols with the most motion. A fourth result passed with insufficient margin. All 60 batches passed physical checks. No public files or solution files were changed.

## Native Harbor 0.28.0 and controls

The first two rows are native Docker trials in the shared main container, both with zero exceptions. Their times use Harbor's verifier timestamps. Other rows use grader time from offline two-CPU containers. Memory is sampled aggregate RSS in bytes, including the grader. Zero indicates rejection before sampling.

| Run | Reward | Pass | Fail | Seconds | Peak RSS |
|---|---:|---:|---:|---:|---:|""")
o=native('oracle')
native('nop')
for name in ['nop','standalone-bypass','naive','invalid','strong']:
    s=row('manual '+name,here/name/'logs')
print("""
The 600 s timeout exceeds four times 43.340774 s (173.363096 s). The starter fails immediately on the first unchanged extension. The standalone solver has no pipeline hooks. The NaN control fails validation. The static prior estimator passes replay but misses every numerical limit. I reused the private independent controls from the preceding repair review, adding an empty-selection guard to the strong control and a separate malformed-output control. No archived round winner was identified.

The strong solver fits two gamma pulses after robust panel selection, interpolates missing data, iteratively inverts the detector mixing, then uses 13 damped robust Gauss–Newton iterations per region with both resets, vascular contamination, fractional delays, drift and log-prior fusion. It completed all batches and failed 42 of 78 limits across all six axes.

## Independent design

All eleven public hashes matched. The public files contain the required institutional MIT attribution and no prohibited paper, personal or machine identifiers. The authorized ARM64 physics-robotics base defaults to root. The task retains the upstream pressure and compartment dynamics. After freezing the independent generator and grader I compared the equations to the scalar upstream models at commit 771c25bea63457ec9bb53e37e1c31a7c3f157e16. The earlier verifier was moved aside unread. The final manifest includes a post-freeze shell cleanup adjustment to restore log directory permissions. The workloads and thresholds stayed frozen.

The 140 checks comprise source integrity, 60 batch validations, one aggregate resource check and 13 sets of six limits. Each batch runs from clean copies of five sources under a distinct unprivileged UID. A call monitor checks pipeline and model execution. The parent reads fixed-size float64 output, checks bounds, normalization, positivity and central volume identity, and reconstructs every time step independently with expm1. Input mutation is checked inside the worker. The checks do not constitute a security sandbox. RSS is sampled and can double-count shared pages or miss short spikes. The CPU task has no GPU, causality or malformed acquisition requirement. A private cross-check over all 60 batches and opposite parameter corners gave maximum errors of 7.11e-15 for states and 1.14e-13 for maps.

Every protocol includes delayed vessel decoys, spikes, contiguous hypoperfusion, noisy priors, two-branch delivery, oscillating blood fraction, baseline drift, time-varying asymmetric detector mixing, three-frame motion excursions and missing observations. Five batches per row each contain 36 strips of 32 regions. Width varies by ±0.32 s around the listed center.

| Regime | dt | Resets | Noise | Mean interior side weight | Dropout | Motion | Blood level | Width |
|---|---:|---|---:|---:|---:|---:|---:|---:|""")
import ast
tree=ast.parse((Path('tasks')/a.name/'tests/experiment.py').read_text())
for i,vals in enumerate(ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='settings')),1):
    print('|',i,'|',vals[0],'|',', '.join(map(str,vals[1:4])),'|',' | '.join(map(str,vals[4:])),'|')
print("""
## Accuracy and repair targets

Margin is 100 × (1 − oracle / ceiling). The repair target is 85% of each ceiling. Values below are unrounded float representations except percentages.

| Regime | Axis | Oracle | Strong | Ceiling | Margin | Repair target |
|---|---|---:|---:|---:|---:|---:|""")
defects=[]
for k,x in o.items():
    i,axis=k
    v=x['value']
    cap=x['limit']
    m=100*(1-v/cap)
    target=round(.85*cap,10)
    print(f"| {i or 'Pool'} | {axis} | {v} | {s[k]['value']} | {cap} | {m:.3f}% | {target} |")
    if m<15:
        defects.append(f"Regime {i} {axis} oracle {v}, ceiling {cap}, margin {m:.3f}%, required <= {target} for 15% headroom.")
print("""
## Reproduction and diagnosis

From the repository root set `id=bme-137-miccai-hemopic-a-physics-informed` and `b=authoring/$id/b-controls`. Run the following commands. Native replay replaces both named jobs under `synth/b-verify-jobs`.

```bash
bash "$b/native.sh"
bash "$b/run.sh" nop standalone-bypass naive invalid strong
bash "$b/witness.sh"
docker rmi -f bmebench-b-$id:verify || true
```

Use zero-based generator arguments and strip/region indices. The RNG seed is [781653, i, j]. Full witnesses are in `b-controls/witness.log`.

* In batch(8,0), strip 22 region 16, lag 7, the true (d,s) is (1.98436595667, 0.08558884531). The oracle returns (0.02, 0.71997569137), giving 1.981073573 s arrival error. Just 47 of 1,152 regions with error above 0.5 s contribute 39.29% of batch arrival error.
* In batch(11,0), strip 11 region 4, lag 2, truth is (5.22597895406, 0.80381764710). The oracle returns (2.08310639087, 0.91), giving 2.930507857 s error. The 36 regions above 0.5 s contribute 38.31%.

Both examples hit internal optimization bounds. Investigate competing direct and delayed branch fits under coherent motion. Try multiple delay and fraction initializations for uncertain regions and compare robust joint residuals across both runs and neighboring detector rows. Check all four repair targets above on fresh native replay. The earlier zero-reset and volume-bound failures did not recur.""")
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2)+'\n')
