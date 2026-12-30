from pathlib import Path
from datetime import datetime
import json
folder=Path(__file__).resolve().parent
a=folder.parents[1]
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):
    return json.loads(p.read_text())
def duration(d):
    return (datetime.fromisoformat(d['finished_at'])-datetime.fromisoformat(d['started_at'])).total_seconds()
runs={}
dur={}
for agent in ('oracle','nop'):
    root=jobs/(task+'-'+agent)
    job=read(root/'result.json')
    assert job['stats']['n_errored_trials']==0 and job['stats']['n_completed_trials']==1
    trial=next(root.glob('*/result.json'))
    data=read(trial)
    assert data['reward_valid']
    dur[agent]=duration(data['verifier']),duration(job)
    runs[agent]=trial.parent/'verifier'
for key,sub in [('standalone-bypass','bypass'),('static','static'),('strong-competent-baseline','competent')]:
    runs[key]=folder/sub/'logs'
report="""# Independent verification of multiplexed tissue imaging

The ten public hashes matched the handoff. Inspection found no identifying references, local paths or mirrors. The authorized arm64 image inherits root. The public CPU contract and zero GPU allocation agree. The acquisition, registration, interpolation, decoding and cell-assignment stages operate on simulated detector arrays. The fixed package uses the upstream registration and decoding kernels with the public tie rule. The complete external repository is unnecessary at runtime.

I set the previous tests aside unread and implemented the generator and grader from the public files before running the oracle. I did not inspect solution source. After the first run I removed a redundant early watchdog cutoff, froze the final files in `b-controls/frozen.sha256` and reran all controls. Field selection and limits stayed fixed.

## Execution and scoring

Harbor 0.28.0 copies the tests into the main container. Each run stages only the five allowed package files and verifies the three fixed files byte for byte. An isolated unprivileged worker uses Landlock and receives read-only arrays. The parent runs the trusted coarse alignment, geometric checks, resampling and export, with bounded binary responses from the worker. It scores one-to-one assignments in original order using weighted squared distances and the specified unmatched cost. Crashes and incomplete runs fail closed. The 580 s deadline sits inside the 600 s Harbor timeout. Combined resident memory is sampled every 80 ms against 3 GiB. Very brief spikes may escape sampling.

Each of 12 fields has equal weight in each mean. Each field and the six-axis mean form 13 mandatory cases in total. All 78 numerical comparisons must pass, alongside the interface checks. A failed worker leaves unrun cases marked incomplete. Regime seeds start at 471093 and increase by 137. Fields vary affine distortion, visibility, brightness, independently lost bits, overlap, colour mixing, debris, read noise, axial coverage, gain and panel size. Site counts are rejection sampled within the contract. Private boundary tests cover invalid geometry, malformed arrays, mask and coordinate violations, a legal active/blank tie and a one-ULP change that selects the blank.

## Results

| Run | Passed | Failed | Reward | Verifier s | Job s | Harbor errors |
|---|---:|---:|---:|---:|---:|---:|
"""
res={}
for key,loc in runs.items():
    d=read(loc/'results.json')
    res[key]=d['cases']
    r=float((loc/'reward.txt').read_text())
    assert r==float(key=='oracle')
    c=d['counts']
    assert c['total']==13
    timing='%.6f | %.3f | 0'%dur[key] if key in dur else "%.3f | — | —"%d['seconds']
    report+=f"| {key} | {c['pass']} | {c['fail']} | {r} | {timing} |\n"
sec=dur['oracle'][0]
assert 4*sec<600
report+=f"""
The timeout is {600/sec:.1f} times the measured oracle verification interval. Peak sampled oracle RSS was {read(runs['oracle']/'results.json')['peak_bytes']/2**20:.1f} MiB. Harbor intervals come from trial and job timestamps. Direct Docker controls use internal verifier time.

The standalone program computed and saved peaks outside the submitted modules. Its results were ignored. The static method used translation alone and classified local maxima by spectral correlation. The competent method iteratively refined fiducial centres, fit affine correspondences, unmixed detector colours, corrected gains, fit robust Gaussian peaks and grouped them by code with exclusive peak use. It completed all fields. No numbered previous round or archived winner was identified for this task.

## Error margins

Headroom is 100 × (1 − error / limit). Displayed values are rounded after scoring.

| Axis | Oracle mean | Strong mean | Mean limit | Margin | Worst oracle | Field limit | Margin | Worst field |
|---|---:|---:|---:|---:|---:|---:|---:|---|
"""
o,s=res['oracle'],res['strong-competent-baseline']
for axis,m,f in zip(o[-1]['metrics'],[.013,.066,.015,.143,.133,.086],[.0175,.083,.029,.168,.143,.105]):
    x=o[-1]['metrics'][axis]
    y=s[-1]['metrics'][axis]
    worst=max(o[:-1],key=lambda c:c['metrics'][axis])
    z=worst['metrics'][axis]
    assert max(x/m,z/f)<=.85
    report+=f"| {axis} | {x:.8f} | {y:.8f} | {m} | {1-x/m:.2%} | {z:.8f} | {f} | {1-z/f:.2%} | {worst['name']} |\n"
report+="""
## Discrimination by field

| Field | Oracle miss | Strong miss | Oracle profile | Strong profile | Strong failed axes |
|---|---:|---:|---:|---:|---|
"""
for u,v in zip(o[:-1],s[:-1]):
    assert 'miss' in v['failed'] and 'profile' in v['failed']
    report+=f"| {u['name']} | "+' | '.join("%.7f"%c['metrics'][axis] for axis in ('miss','profile') for c in (u,v))+" | "+', '.join(v['failed'])+' |\n'
report+="""
Native outputs are in the task's oracle and nop job directories under `synth/b-verify-jobs`. The other control scripts, logs, boundary probes and report generator are in `b-controls/independent`.
"""
(a/'B-REPORT.md').write_text(report)
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=task,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=sec,total_hidden_cases=13,wrong_controls_failed=4,independent_oracle_verified=True),indent=2)+'\n')
