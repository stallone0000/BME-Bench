from pathlib import Path
import datetime,json
a=Path.cwd().parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):return json.loads(p.read_text())
def native(agent):
    trial=next((jobs/(a.name+'-'+agent)).glob('*/result.json'))
    d=read(trial)
    assert d['exception_info'] is None and d['reward_valid']
    t=d['verifier']
    seconds=(datetime.datetime.fromisoformat(t['finished_at'])-datetime.datetime.fromisoformat(t['started_at'])).total_seconds()
    root=trial.parent/'verifier'
    print('|',agent,'|',trial.parent.name,'|',(root/'reward.txt').read_text().strip(),'|',seconds,'|',read(root/'results.json')['worker_sec'],'| 0 |')
    return read(root/'results.json')
print("""# Independent verification requires oracle repair

The native oracle failed the optical map limits. Keep the fixtures and thresholds fixed. The strong control recovered the map accurately but failed two temporal requirements.

## Public checks and independence

All nine handoff hashes matched. Text review and byte scans including calibration found no provenance or local identifiers. The authorized arm64 neuro-signal base retains root. The contract specifies offline inputs, absolute density, signed timing, FFT bins, tie handling and aggregation. The spatial convolution, hard codebook lookup and decoder form a real fixed measurement pipeline. The earlier tests were moved unread to blind.Kg5tw6/previous. The nine hashes in blind-freeze.sha256 were recorded before solution access and rechecked after grading.

## Native Harbor 0.28.0

| Agent | Trial | Reward | Verifier seconds | Worker seconds | Exceptions |
|---|---|---:|---:|---:|---:|""")
o=native('oracle')
native('nop')
print("""
The 600 s budget exceeds four times the oracle verification duration of 12.981600 s. The inference limit is 500 s. The worker runs without privileges on CPU, with a 3 GiB sampled aggregate RSS guard. Sampling may miss short spikes and can count shared pages twice. Manual Docker controls also use a 3 GiB cgroup limit. The task has no GPU allocation.

## Workloads and scoring

Each family contains three equally weighted independent clips. The generator uses varying cardiac phase, harmonics and amplitude, quadratic illumination, per-site reflected color and drift, achromatic interference, persistence through missing frames, contiguous glare, shot noise and 12-bit quantization. The clean codec screens intrinsic distortion before camera simulation. Stressors vary by profile below. The grader uses only in-contract acquisitions. It rejects malformed arrays, nonfinite values, invalid amplitudes, degenerate decoded signals and premature exits.

The parent compares protected bytes with frozen copies, sends one clip at a time and recomputes the map and both decoded signals from pristine modules. The worker invokes both required methods. Temporary files are removed on exit. Counts reflect 36 clips, with all three marked failed for a failed family mean. The separate pooled gate is mandatory.

| Run | Passed | Failed | Failed regime means | Peak violations by clip | Reward |
|---|---:|---:|---:|---:|---:|""")
runs={k:read(Path(k)/'results.json') for k in ['nop','standalone','static','strong','hybrid']}
for k,d in [('native oracle',o),*runs.items()]:
    complete=d['pooled'] is not None
    f=sum(not x['pass_mean'] for x in d['families'].values())
    p=sum(any(x>y for x,y in zip(c['metrics'][5:],[.9,2.45,2,1.3])) for c in d['cases']) if complete else 'unscored'
    print('|',k,'|',d['counts']['pass'],'|',d['counts']['fail'],'|',f if complete else 'unscored','|',p,'|',float(d['global_pass'] and not d['counts']['fail']),'|')
print("""
The starter and compiled standalone estimator fail at the missing methods. Static uses a fixed gain and a band-limited chromatic median. Strong alternates robust field regression with tile-specific cosine drift, color and gain regression, interpolates gaps, inverts persistence and smooths the pulse. Its pooled rate and slow-regime code errors both fail. Hybrid is a private post-freeze feasibility check using strong logits and oracle traces and estimation. It is excluded from the four wrong controls. The preceding archived B decision was a repair request. No numbered winning strategy was identified.

## Numerical comparison

Headroom is 100 × (ceiling − error) / ceiling. Regime rows use each method's worst three-clip mean. Peak rows use maxima over all clips. All decisions use unrounded values.

| Scope | Metric | Oracle | Strong | Hybrid | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|""")
s,h=runs['strong'],runs['hybrid']
for scope,limits in [('pool',[.13,.263,.1445,.17,.0945]),('regime',[.19,.49,.33,.2,.3]),('peak',[.9,2.45,2,1.3])]:
    for i,limit in enumerate(limits,5 if scope=='peak' else 0):
        def value(d):
            if scope=='pool':return d['pooled'][i]
            if scope=='regime':return max(v['mean'][i] for v in d['families'].values())
            return max(v['metrics'][i] for v in d['cases'])
        print('|',scope,'|',o['metrics'][i],'|',value(o),'|',value(s),'|',value(h),'|',limit,'| %.3f%% |'%(100*(1-value(o)/limit)))
print("""
| Regime | Oracle map | Strong map | Oracle codes | Strong codes |
|---|---:|---:|---:|---:|""")
for k,v in o['families'].items():
    b=s['families'][k]['mean']
    print('|',k,'|',v['mean'][4],'|',b[4],'|',v['mean'][3],'|',b[3],'|')
print("""
## Counterexample and replay

From the task root run `(cd tests && sha256sum -c ../../../authoring/"""+a.name+"""/blind-freeze.sha256)`. Run native Harbor with the task path and oracle and nop agents. In b-controls run `bash run.sh nop standalone static strong` followed by `bash hybrid.sh`. The diagnostic.py script runs inside the same image with tests and solution mounted at their absolute container paths. Its log lists the worst tile of each light clip.

Use phantom.make with kind light and indices 1 and 2, seeds 593734 and 593735. The 16-unit quadratic coefficients vary independently. The oracle predicts 7.681883811950684 at (7, 0) against 4.02470699505206 and 2.6320306062698364 at (7, 7) against 3.962889263920631. Both exceed the 1.30 absolute error bound. The pooled map also remains above the 15% margin target of 0.080325 even if the light family is omitted. Review shrinkage of quadratic terms and attenuation of large smooth spatial changes by the outlier weights. Compare with strong.py's lightly regularized reference fit before recalibrating the temporal path. Preserve the original task solution for baseline comparisons.""")
