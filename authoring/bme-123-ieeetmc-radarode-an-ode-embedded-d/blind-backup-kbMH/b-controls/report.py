from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
task=b.parent.name
def load(p): return json.loads(p.read_text())
def native(mode):
    root=Path('synth/b-verify-jobs')/(task+'-'+mode)
    job=load(root/'result.json')
    assert job['stats']['n_errored_trials']==0
    trial=next(root.glob('*/result.json'))
    assert load(trial)['exception_info'] is None
    v=load(trial)['verifier']
    seconds=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
    return trial.parent/'verifier',seconds
def result(folder):
    return load(folder/'results.json'),float((folder/'reward.txt').read_text())
o,sec=native('oracle')
n,ns=native('nop')
data={'oracle':result(o),'Harbor nop':result(n)}
for mode in 'nop standalone-bypass static strong partial crash nan dtype shape bounds tamper'.split():
    data[mode]=result(b/mode)
assert sec<=150
for key,(d,reward) in data.items():
    assert reward==float(key=='oracle'),key
    cases=d['cases']
    assert d['counts']==dict(total=len(cases), **{'pass':sum(c['passed'] for c in cases),'fail':sum(not c['passed'] for c in cases)})
    if key=='tamper':
        assert d['families']=={'integrity':False}
        continue
    assert len(cases)==174 and 'execution' not in d['families']
    assert [(c['family'],c['name']) for c in cases]==[(c['family'],c['name']) for c in data['oracle'][0]['cases']]
    records=[c for c in cases if c['name'].isdigit()]
    assert len({(c['family'],c['name']) for c in records})==108
    invalid=[c for c in records if c['metrics'] is None]
    if key in ('nop','Harbor nop','standalone-bypass'):
        assert len(invalid)==108 and all('NotImplementedError' in c['error'] for c in invalid)
    if key=='partial':
        assert invalid==[records[0]] and 'probe' in invalid[0]['error']
    if key in ('crash','nan','dtype','shape','bounds'):
        assert len(invalid)==108
    scores=[c for c in cases if 'limit' in c]
    assert len(scores)==65
    for c in scores:
        group=[r for r in records if c['family'] in ('pooled',r['family'])]
        valid=[r for r in group if r['metrics'] is not None]
        if len(valid)!=len(group):
            assert c['value'] is None and not c['passed'] and c['valid_records']==len(valid) and c['expected_records']==len(group)
        else:
            axis=['R','RR','T','wave','cycle'].index(c['name'])
            assert abs(c['value']-sum(r['metrics'][axis] for r in valid)/len(valid))<1e-12
            assert c['passed']==(c['value']<=c['limit'])
            if key=='oracle': assert c['value']<=.85*c['limit']
    if key=='oracle':
        for c in records:
            r,gap,low,high=c['bounds']
            assert r<=.85*5.25 and gap>=1.15*450 and max(1-low,high-1)<=.85*.065
    if key=='strong':
        assert len({r['family'] for r in records if not r['passed']})>=2
print(f"""# Independent verification of the chest phantom

## Scope and reproducibility

All twelve handoff hashes matched. I found no identifying publication details, usernames, hosts, internal paths, mirrors or URLs in the public files. The authorized ARM64 neuro-signal base inherits root. The contract specifies ordinal matching, fractional deposition, first maxima, units and inclusive limits. No clinical use is implied.

This repair retains the independent blind generator and readout. I froze the revised suite before the new runs and left the solution unopened. The manifest is in `b-controls/freeze.sha256`. Run `sha256sum -c ../../../authoring/{task}/b-controls/freeze.sha256` from the task tests directory. No public files changed. The workload uses NumPy seed vectors [716529, k, j] for zero-based regime and recording indices. The independent audit checked dimensions, finiteness, nominal norms, margins, intervals and actuator bounds on all 108 records. Its digest is in `b-controls/audit.log`.

The twelve regimes cover full orientation sweeps, short intervals, long intervals, alternating rhythm and contraction, weak first packets, weak second packets, motion surges, targeted receiver bursts, coincident returns, sweeping echo delays, extreme interval pairs and combined disturbances. Each contributes nine recordings with 32 beats each. Weights are equal per recording. There are 108 joint corruption and interface checks, 60 regime limits, five pooled limits and one integrity check. All 174 must pass. Each child failure or invalid prediction fails its recording and verification continues. An incomplete group fails all five limits with null values and explicit valid and expected counts. The verifier never averages a subset. A failed source check prevents execution. Worker transport failures and watchdog timeouts have separate execution failures.

Only the named source modules enter the temporary package. The verifier checks file types, sizes, marker prefixes and fixed bytes. A separate unprivileged worker forks a fresh child per record, calls both evaluation-mode PyTorch heads under no_grad and returns dense float64 coordinates. The trusted parent computes truth and predictions through its own fixed upstream PQRST ODE and interval-dependent ECG assembly. Workspace predictions have no scoring path. Child RSS polling and wait4 peak checks enforce 3 GiB. The CPU-only worker uses single-thread math. Audit hooks restrict I/O and process creation but do not guarantee containment of arbitrary native code. A 580-second watchdog starts with a zero reward and a failure record.

## Native Docker runs

Harbor 0.28.0 ran with network disabled and zero GPUs. Oracle verification took {sec:.6f} s and nop took {ns:.6f} s. Both jobs had zero exceptions. The 600 s timeout gives {600/sec:.2f}× the measured oracle duration. Oracle peak child RSS was {data['oracle'][0]['peak_kib']} KiB. Jobs are under `synth/b-verify-jobs/{task}-{{oracle,nop}}`.

Both native runs covered 108 distinct recording IDs and all 65 aggregates. The nop child raised NotImplementedError 108 times. All 65 aggregate values are null, with zero valid predictions. Integrity alone passed. The report script checks these receipts, recomputes available means from recording metrics and verifies all oracle margins.
 
## Control matrix

| Run | Passed | Failed | Total | Failed regimes | Reward |
|---|---:|---:|---:|---:|---:|""")
for key,(d,reward) in data.items():
    c=d['counts']
    f=d['families']
    bad=sum(not v for k,v in f.items() if k not in ('integrity','pooled','execution')) if c['total']==174 else 'stopped'
    print(f"| {key} | {c['pass']} | {c['fail']} | {c['total']} | {bad} | {reward} |")
print("""
The four required controls are untouched nop, an independently compilable standalone predictor with a workspace artifact, a uniform timing and neutral shape model, and strong. The independent strong solver uses quiet covariance whitening, dual packet correlations, count-constrained dynamic programming, fractional least squares, three alternating echo fits, Savitzky–Golay orientation smoothing and a shared-angle refit before actuator inversion. The partial probe failed only on drift recording 0 (length 5422). The remaining 107 records produced metrics. All five drift and five pooled values were null. The other 55 aggregate values were computed. This is evolution round zero. The last six probes test exceptions, nonfinite entries, wrong dtype, wrong shape, out-of-range controls and immutable code edits.

For manual reproduction build the environment as `bmebench-b-"""+task+""":verify` and run `bash authoring/"""+task+"""/b-controls/run.sh nop standalone-bypass static strong partial crash nan dtype shape bounds tamper` from repository root. Remove the manual image after replay.

## Accuracy

Margins use 100 × (1 − oracle/ceiling). Timing uses ms and voltage uses mV. Each row compares unrounded per-record means.

| Regime | Axis | Oracle | Strong | Ceiling | Margin |
|---|---|---:|---:|---:|---:|""")
for i,c in enumerate(data['oracle'][0]['cases']):
    if 'limit' not in c: continue
    values=[data[key][0]['cases'][i]['value'] for key in ('oracle','strong')]
    print('|',c['family'],'|',c['name'],'|',' | '.join(map(str,values)),'|',c['limit'],'|',f"{100*(1-c['value']/c['limit']):.3f}% |")
print("""
## Beat-level safeguards

| Run | Maximum absolute R error (ms) | Minimum separation (ms) | Minimum peak ratio | Maximum peak ratio |
|---|---:|---:|---:|---:|
| Limits | 5.25 | 450 | 0.935 | 1.065 |""")
for key in ('oracle','strong'):
    columns=zip(*(x['bounds'] for x in data[key][0]['cases'] if 'bounds' in x))
    print('|',key,'|',' | '.join(str(fn(v)) for fn,v in zip((max,min,min,max),columns)),'|')
print("""
The least accuracy headroom was 23.810% for pooled RR. The maximum absolute R error leaves 23.21% and the largest absolute deviation of the peak ratio from one leaves 33.54% of its allowed 0.065. The minimum spacing exceeds the 450 ms floor by 16.06% of that floor.

## Discrimination and decision

The strong solver meets all 65 average limits. Each failure below breaches both the 5.25 ms timing bound and one side of the allowed peak ratio interval. To reproduce, run the strong control and inspect the zero-based recording in its results file. The seed vector is [716529, k, j].

| Regime | k | j | Oracle max R | Strong max R | Oracle peak ratio range | Strong peak ratio range |
|---|---:|---:|---:|---:|---|---|""")
for i,c in enumerate(data['strong'][0]['cases']):
    if c['passed']: continue
    v=c['bounds']
    w=data['oracle'][0]['cases'][i]['bounds']
    print(f"| {c['family']} | {(i-1)//14} | {c['name']} | {w[0]} | {v[0]} | {w[2]}–{w[3]} | {v[2]}–{v[3]} |")
print("""
All four mandatory controls failed. An earlier pre-repair reference solution passed the original freeze. That historical comparison was outside the four required controls and there is no preceding evolution round.""")
