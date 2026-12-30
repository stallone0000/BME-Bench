from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent
id=a.name
def load(p):return json.loads(p.read_text())
runs={}
seconds={}
report=['''# Independent verification of pulse calibration

I rechecked the public surface against the handoff and verified all six previous verifier hashes before the B1 repair. The solution remained unopened. Only worker.py and grade.py changed. The refreshed hashes are in b-controls/frozen.sha256. Seeds, acquisition, decoder, metrics, limits and public files are unchanged.

The anonymous public files contain no identifying source or host strings. The binary is a contiguous parameter stream consumed to EOF. The authorized arm64 imaging base inherits root. The task explicitly requires CPU execution with two cores and zero GPUs. Both original train_utils classes participate, including the dataset window normalization, paired convolutional branches, attention and skip connections. The independent decoder reads the supplied parameters. This is simulated sensor calibration with a frozen model. No clinical efficacy is inferred.

## Workload and checks

Each of twelve regimes contributes five records with equal weight. The 60 integrity cases check finite real vectors, offset bounds, decoder amplitude, slew and peak counts. Six errors each have twelve regime checks and one pooled check. Source integrity and exact same-process replay bring the total to 140. Each hook attempt now returns a fixed-size frame with a separate error field. An ordinary exception in demixing, conditioning or conversion leaves the next record and replay runnable. The parent rejects missing predictions before decoding, fails replay if either copy is invalid and records null for every mean with missing data. No mean excludes a failed record. Fatal process or source failures still fail closed. Every check is mandatory.

The generator uses varying Gaussian pulse components, beat intervals, respiratory modulation and alternating amplitude. Clean traces were screened with the public decoder before freeze to avoid excessive intrinsic distortion. No candidate predictions were used to select seeds. The acquisition model adds two nuisance fields, signed spatial responses, heteroscedastic noise, overlapping coherent bursts, quantization, dropouts and asynchronous recovery. It uses nearest-edge optical filtering, fractional interpolation and five moving clock knots. All records are in contract. Malformed-output probes separately exercised extra dimensions, NaNs and complex values.

The root parent validates the protected source and parameter hashes and compares existing class operations by syntax tree. An unprivileged worker calls both methods on fresh arrays, returning fixed-size float64 data. Only the parent scores the traces. Tests and results are root-only during execution. Cleanup removes temporary input and output. The worker has a 570 s deadline. Group RSS is sampled every 40 ms against 3 GiB, so short spikes could escape detection and shared pages may be counted twice. Direct Docker controls additionally use a 3 GiB cgroup. No VRAM is needed.

## Native Harbor 0.28.0 with Docker

| Agent | Reward | Exceptions | Verify seconds | Trial seconds | Peak sampled worker MiB | Passed | Trial suffix |
|---|---:|---:|---:|---:|---:|---:|---|''']
for agent,reward in [('oracle',1.),('nop',0.)]:
    job=Path('synth/b-verify-jobs')/(id+'-'+agent)
    trial,=job.glob('*/result.json')
    obj=load(trial)
    path=trial.parent/'verifier'
    assert obj['reward_valid'] and obj['exception_info'] is None and float((path/'reward.txt').read_text())==reward==obj['verifier_result']['rewards']['reward']
    run=load(path/'results.json')
    assert run['counts']['total']==140 and run['traversal']['records']==60 and run['traversal']['replay_attempted']
    assert run['traversal']['missing']==(60 if agent=='nop' else 0)
    if agent=='nop':
        assert run['traversal']['replay_error']=='demix: NotImplementedError'
        assert sum(c.get('error')=='demix: NotImplementedError' for c in run['cases'])==60
        assert sum('value' in c and c['value'] is None and not c['pass'] and c['missing_records']==(60 if c['family']=='pooled' else 5) for c in run['cases'])==78
        assert run['counts']['pass']==1
    runs[agent]=run
    def elapsed(d):return (datetime.fromisoformat(d['finished_at'])-datetime.fromisoformat(d['started_at'])).total_seconds()
    seconds[agent]=elapsed(obj['verifier'])
    report.append(f"| {agent} | {reward} | 0 | {seconds[agent]:.6f} | {elapsed(obj):.6f} | {run['peak_rss_bytes']/2**20:.2f} | {run['counts']['pass']}/140 | {trial.parent.name.split('__')[-1]} |")
sec=seconds['oracle']
assert 4*sec<=600
oracle=runs['oracle']
assert oracle['cases']==load(b/'initial.json')['cases']
report.append(f'''
The 600 s allocation covers {600/sec:.2f} times oracle verification. All oracle cases matched the initial run exactly. Native evidence is under synth/b-verify-jobs/{id}-{{oracle,nop}}. The native rerun log is b-controls/harbor.log.

## Discrimination

The four required controls and a fifth archived winner ran in fresh network-disabled containers. The control implementations were retained from the previous independent B run. The bypass writes a standalone estimator and saved prediction. Static demixes and interpolates without clock correction. Strong uses iteratively reweighted spatial regression, bounded robust registration and six sparse joint fits with a third-difference penalty. The previous multiscale winner uses five differencing spans and two successive robust losses for registration. The starter and bypass each raise NotImplementedError on all 60 demix calls and the replay. Only source integrity passes. All 78 means are unavailable for these two controls, indicated by dashes in the comparison. In a separate fault injection, the second condition call of the strong control raised ValueError. The affected record and 12 dependent means failed. All other 127 checks matched the unmodified strong control exactly (b-controls/partial.sh).

| Run | Reward | Pass | Fail | Failed regimes | Failed pooled axes |
|---|---:|---:|---:|---:|---|''')
for k in ['nop','standalone-bypass','static','strong','multiscale']:
    assert float((b/k/'reward.txt').read_text())==0
    control=load(b/k/'results.json')
    assert control['counts']['total']==140 and control['traversal']['replay_attempted']
    if k=='nop':assert control['cases']==runs['nop']['cases']
    runs[k]=control
for k,r in runs.items():
    fails=[c for c in r['cases'] if not c['pass']]
    n=len({c['family'] for c in fails}-{'interface','pooled'})
    pooled=[c['name'] for c in fails if c['family']=='pooled']
    if k in ('strong','multiscale'):assert n>=2
    counts=r['counts']
    report.append(f"| {k} | {float(not fails)} | {counts['pass']} | {counts['fail']} | {n if counts['total']==140 else '—'} | {', '.join(pooled) or ('none' if counts['total']==140 else '—')} |")
report.append('''
## Oracle margins

Margins are 100 × (limit − error) / limit. The worst group on each axis determines the minimum regime margin. Offset bounds are an inclusive input and output domain.

| Axis | Mean | Limit | Margin | Worst regime | Mean | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|''')
def cell(v,l):
    assert v<=.85*l
    return f'{v:.9f} | {l} | {100*(1-v/l):.2f}%'
for c in oracle['cases']:
    if c['family']=='pooled':
        worst=max((x for x in oracle['cases'] if x['name']==c['name'] and x['family']!='pooled'),key=lambda x:x['value'])
        report.append(f"| {c['name']} | {cell(c['value'],c['limit'])} | {worst['family']} | {cell(worst['value'],worst['limit'])} |")
for i,(axis,l) in enumerate(zip(['amplitude','slew','peak count difference'],[3.1,.71,1])):
    v=max(c['bounds'][i] for c in oracle['cases'] if 'bounds' in c)
    report.append(f'| {axis} | — | — | — | worst record | {cell(v,l)} |')
for title,rows in [('Pooled comparison',[(k,r,'pooled') for k,r in runs.items() if r['counts']['total']==140]),('Oracle acquisition regimes',[(k,oracle,k) for k in oracle['families'] if k not in ('interface','pooled')])]:
    report.append(f'''
## {title}

| Run | Waveform | Slope | Spectrum | Timing ms | Registration ms | Rebound |
|---|---:|---:|---:|---:|---:|---:|''')
    for k,r,f in rows:
        report.append('| '+k+' | '+' | '.join((f"{c['value']:.9f}" if c['value'] is not None else '—') for c in r['cases'] if c['family']==f and 'value' in c)+' |')
(a/'B-REPORT.md').write_text('\n'.join(report)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=id,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=sec,total_hidden_cases=oracle['counts']['total'],wrong_controls_failed=4,independent_oracle_verified=True),indent=2)+'\n')
