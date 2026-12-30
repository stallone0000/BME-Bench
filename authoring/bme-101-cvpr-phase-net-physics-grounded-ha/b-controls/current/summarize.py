import json, datetime
from pathlib import Path
base=Path(__file__).resolve().parent
author=base.parents[1]
def read(p):
    return json.loads(p.read_text())
def duration(d):
    return (datetime.datetime.fromisoformat(d['finished_at'])-datetime.datetime.fromisoformat(d['started_at'])).total_seconds()
def result(d,reward):
    data=read(d/'results.json')
    assert float((d/'reward.txt').read_text())==reward
    assert data['counts']['total']==66 and (data['counts']['pass']==66)==bool(reward)
    return data
lines=['''# Independent verification after the chirp repair

**Ready for Role C.** All four required controls and the archived winner failed. The reference passed all 65 quantitative limits and the mandatory interface check in both native Harbor and an offline Docker replay.

## Scope and independence

The eight public files matched PUBLIC-HANDOFF.md. No paper, venue, identity, URL, machine or private path leaks were found. The image uses the root default on bmebench-base-neuro-signal:arm64. The CPU path preserves the upstream spatial softmax and gated residual operators, checked against PhaseNet.py lines 207–228 and 275–292. The benchmark supplies causal left context and fixed taps. These are simulated optical measurements with no clinical validation.

I wrote and hashed a complete blind verifier and independent camera before opening the solution or prior test sources. The original draft is in b-controls/current/blind. Its independently sampled fields and shorter outages differed from the fixed suite named in the contract. For scoring I retained the independent physiology, rank check, workers and scorer and matched the fixed acquisition schedule, field laws and RNG sequence from the preserved camera. The final freeze is b-freeze.sha256. No numerical limits were changed. The fixed data therefore share the prior acquisition design. The private audit in b-controls/current/audit.py verified exact equality of all 48 sets of camera frames, interference, waveform and rate targets with b-prior-snapshot/tests/camera.py. It also checked outage bounds, readout prefix invariance and an independent NumPy reconstruction of spatial weights, spread and both gated outputs. Maximum absolute feature discrepancy was 7.22 × 10⁻¹⁵.

## Measurement and safeguards

Each regime contains two direct harmonic and two driven compliant tissue recordings, each with 840 exposures and four outages. The table gives clock center and excursion in Hz, ordinary missing site count, blackout range in frames, light field scale and noise scale. Three additional channels of high sensor noise move to different sites across rows. Motion can track the cardiac clock, with independent tint, moving glare and a common spatial ripple. Per recording the verifier checks the seven-site interference floor and positive definiteness after eliminating frame intercepts.

| Regime | Center | Excursion | Missing | Outage | Light | Noise |
|---|---:|---:|---:|---:|---:|---:|''']
import ast
rows=ast.literal_eval((author.parents[1]/'tasks'/author.name/'tests/camera.py').read_text().split('ROWS = ')[1].split('TAU =')[0].strip())
for i,(f,d,m,g,s,n) in enumerate(rows,1):
    lines.append(f'| R{i:02} | {f} | {d} | {m} | {2*g}–{2*g+3} | {s} | {n} |')
lines.append('''
The trusted parent verifies core.py byte for byte and executes its private copy. Fresh unprivileged workers under distinct UIDs get only their source and successive single observations via fixed-size pipes. Each answer gates release of the next observation within that stream. Only immutable readout features pass to the tracker. Recording order is seeded. The parent validates shapes, real finite numbers, logit and telemetry bounds and the actual 0.16 weight cap. It scores targets 120–833 at delay six, including error 119 for the first slope. Regional and blackout errors use target visibility. Each mean pools eligible samples within the group before taking any root.

The shell initializes a failing result, enforces the 580 s Python deadline and removes scratch files on exit. A watchdog samples proportional memory plus swap or falls back to RSS every 100 ms. It may miss transient peaks or double count shared pages in fallback mode. The offline replay used a 3 GiB cgroup with swap disabled and two CPUs. UID isolation and Python audit hooks limit ordinary side channels but do not provide a hostile native-code sandbox. No precomputed workspace outputs are read.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Verification s | Job s | Sampled MiB |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for name,reward in [('oracle',1.),('nop',0.)]:
    folder=base/('native-'+name)
    data=result(folder,reward)
    job=read(folder/'job.json')
    trial=read(folder/'trial.json')
    assert not job['stats']['n_errored_trials'] and trial['exception_info'] is None
    assert trial['reward_valid'] and trial['verifier_result']['rewards']['reward']==reward
    sec=duration(trial['verifier'])
    if name=='oracle':
        timing=sec
        oracle=data['cases'][1:]
    lines.append(f"| {name} | {reward} | {data['counts']['pass']} | {data['counts']['fail']} | 0 | {sec:.6f} | {duration(job):.3f} | {data['peak_kib']/1024:.2f} |")
assert timing*4<=600
assert result(base/'repeat/logs/verifier',1.)['cases'][1:]==oracle
lines.append(f'''
The 600 s verifier timeout is {600/timing:.2f} times the oracle verification interval. The offline replay matched every unrounded metric. Harbor's host-side pricing lookup fell back to local data. The verifier uses no network.

## Controls

| Control | Pass | Fail | Reward | Regimes failing at least two metrics |
|---|---:|---:|---:|---:|''')
controls={}
for name in ['nop','standalone-bypass','static','strong-competent-baseline','archived-chirp','badshape','nan','cap']:
    d=result(base/name/'logs/verifier',0.)
    controls[name]=d['cases'][1:]
    misses=sum(c['fail']>=2 for f,c in d['families'].items() if f.startswith('R'))
    if name in ('strong-competent-baseline','archived-chirp'): assert misses==12 and d['cases'][0]['pass']
    count=misses if d['cases'][0]['pass'] else 'unscored'
    lines.append(f"| {name} | {d['counts']['pass']} | {d['counts']['fail']} | 0.0 | {count} |")
lines.append('''
An interface failure leaves all 65 mandatory comparisons unsatisfied with null values. The starter raises at first use. The standalone median optical estimator and FFT lack the required streaming entry points. The static control weights by inverse variance and holds the delayed signal during loss with a fixed rate. Additional controls return an invalid shape, NaN or concentrated attention.

The strong control uses recursive optical regression, global sinusoid estimation, Gaussian interference weighting, capped moment balancing, gate inversion, spectral acquisition, bounded frequency refinement and regularized three-harmonic regression. It passed regional interference in every row and pooled, missing all other axes in every row. The archived chirp code is unchanged from b-controls/chirp and missed all 65 quantitative limits.

## Oracle headroom and discrimination

Margins use 100 × (1 − error / ceiling). All decisions use full precision. The following table includes every continuous SLA.

| Group | Axis | Oracle | Ceiling | Margin | Strong | Archived |
|---|---|---:|---:|---:|---:|---:|''')
for i,c in enumerate(oracle):
    margin=100*(1-c['value']/c['limit'])
    assert margin>=15
    lines.append(f"| {c['family']} | {c['name']} | {c['value']:.9f} | {c['limit']:.4f} | {margin:.3f}% | {controls['strong-competent-baseline'][i]['value']:.9f} | {controls['archived-chirp'][i]['value']:.9f} |")
lines.append('''
## Evidence

Native jobs are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. Private snapshots, logs, control sources, harbor.sh and run.sh are under b-controls/current. Run the shell scripts from the benchmark root. The four required controls are counted separately from the archived strategy and the three invalid-output probes.''')
(author/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_c',task_id=author.name,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=timing,total_hidden_cases=66,wrong_controls_failed=4,independent_oracle_verified=True)
(author/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
