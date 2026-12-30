from pathlib import Path
from datetime import datetime
import json
here=Path(__file__).resolve().parent
author=here.parent
task=author.name
jobs=author.parents[1]/'synth'/'b-verify-jobs'
load=lambda p:json.loads(p.read_text())
def duration(d):
    return (datetime.fromisoformat(d['finished_at'])-datetime.fromisoformat(d['started_at'])).total_seconds()
runs={}
timing={}
for mode in ('oracle','nop'):
    job=jobs/(task+'-'+mode)
    trial=next(job.glob('*/result.json'))
    j=load(job/'result.json')
    t=load(trial)
    assert j['stats']['n_errored_trials']==0 and t['exception_info'] is None and t['reward_valid']
    timing[mode]=(duration(j),duration(t['verifier']))
    runs[mode]=trial.parent/'verifier'
for mode in ('standalone-bypass','static','strong'):
    runs[mode]=here/mode
results={k:load(v/'results.json') for k,v in runs.items()}
rewards={k:float((v/'reward.txt').read_text()) for k,v in runs.items()}
assert rewards['oracle']==1 and rewards['nop']==0 and timing['oracle'][1]<150
O=results['oracle']['cases']
B=results['strong']['cases']
assert all('scores' in x for x in B)
assert all(not set(x['failed']).intersection(('state','speed','flux')) for x in B)
lines=[]
emit=lines.append
emit("""# Blind verification of paired-cell pulse dosimetry

## Scope and independence

I checked the public handoff hashes and inspected the public code, data, license links and task metadata. I found no identifying research or host references. The arm64 physics-robotics base retains root. The adapted water kinetics, species layout, repeated-reactant convention, pulse chunks and fixed rate calculation are used in the scored replay. The input is a simulated phantom with no clinical inference.

I moved the existing tests aside unread and froze the independent grader before inspecting the solution. The manifest is in `b-controls/frozen.sha256`. No previous-round strategy was present. No public files or oracle files were changed.

## Hidden design

Each family contributes two records with equal weight. The pooled case takes the RMS across all 12 records for each axis. All 13 cases are mandatory.

| Family | Stress |
|---|---|
| Flash | Microsecond irradiation and short dark intervals, LET endpoints |
| Depletion | Target oxygen of 0.45 and 1.6 µM |
| Alkaline | High initial pH and large oxygen shifts |
| Acidic | pH down to 6.4 and an anoxic target |
| Fractionated | Dark intervals spanning multiple orders of magnitude |
| Mixed | Abrupt rate changes including a 0.6 s pulse |

Fixed independent seeds drive swept-frequency dose variation, trend, jitter, channel mixing, detector persistence, offsets, drift, six burst errors, missing samples and complete gate outages. All trains total 30 Gy in 500 s. The four noise scales are (0.00035, 0.00046, 0.00068, 0.00058) multiplied by 1, 1.16 or 1.32. Each reading has a 6.5% chance of dropout in addition to one two- or three-gate outage per record. The public contract gives no required behavior for malformed inputs, so malformed cases are checked at the result boundary.

The verifier checks the hashes of all five immutable files and the syntax trees of the preserved chunk definitions. It runs the supplied bench.py with fresh NPZ paths for each record and ignores workspace outputs. It checks shapes, finite values, positivity, dose bounds, total dose and three consistency limits. Independent propagation integrates 15 species and three gross amounts with the public rate kernel and its Jacobian. LSODA handles short spans and Radau handles spans over 50 ms. Each estimate is replayed separately from the hidden truth. Process-group RSS is sampled every 50 ms against 3 GiB. Sampling can miss short spikes and does not provide a security sandbox. The verifier needs no network.

## Native Harbor 0.28.0

| Agent | Reward | Job seconds | Verify seconds | Exceptions |
|---|---:|---:|---:|---:|""")
for m,(j,t) in timing.items():emit(f'| {m} | {rewards[m]} | {j:.6f} | {t:.6f} | 0 |')
emit(f"\nThe 600 s timeout is {600/timing['oracle'][1]:.2f} times the measured oracle verification duration. Maximum sampled oracle RSS was {max(x['peak_bytes'] for x in O[:-1])/2**20:.2f} MiB. Native artifacts are in `synth/b-verify-jobs/{task}-{{oracle,nop}}`.")
emit("""
## Control matrix

| Run | Passed | Failed | Reward | Failed record families |
|---|---:|---:|---:|---|""")
for k,v in results.items():
    c=v['counts']
    failed=sorted({x['family'] for x in v['cases'][:-1] if not x['pass']})
    emit(f"| {k} | {c['pass']} | {c['fail']} | {rewards[k]} | {', '.join(failed) or 'none'} |")
emit("""
The untouched starter raises at reconstruction. The standalone approximation compiles and fails the driver hash check before any records run. Static uses nominal doses with full forward integration. Strong uses six Gauss–Newton iterations with implicit sensitivity propagation, calibrated detector recursion, a log-dose prior, exact total normalization, joint offset and drift fitting, and robust Cauchy reweighting. It estimates individual deviations without explicitly fitting the swept sinusoid. Both controls use the full mass-action Jacobian and integrate gross pathways. Private implementations and results are under `b-controls/`.

## Accuracy

Headroom is 100 × (limit − oracle error) / limit. Worst means the largest record RMS on that axis.

| Axis | Scope | Oracle | Strong | Limit | Headroom |
|---|---|---:|---:|---:|---:|""")
def metrics(rows,axis,scope):
    return rows[-1]['scores'][axis] if scope=='pooled' else max(r['scores'][axis] for r in rows[:-1])
defects=[]
comparison=[]
for axis,p,w in zip(O[-1]['scores'],[.029,.00273,.00150,.00144,.0352,.0168],[.0404,.00495,.00214,.00284,.0584,.0216]):
    for scope,limit in [('pooled',p),('worst',w)]:
        o,b=[metrics(rows,axis,scope) for rows in (O,B)]
        margin=100*(1-o/limit)
        emit(f'| {axis} | {scope} | {o:.12g} | {b:.12g} | {limit} | {margin:.2f}% |')
        comparison.append(f'{axis} {scope} oracle={o:.12g}, strong={b:.12g}, limit={limit}')
        if margin<15:defects.append(f'{axis} {scope} headroom {margin:.2f}%')
emit('\n| Consistency maximum | Oracle | Limit | Headroom |\n|---|---:|---:|---:|')
for i,(name,m) in enumerate(zip(['State','Turnover','Transformed speed'],[2e-6,2e-6,2e-4])):
    x=max(r['consistency'][i] for r in O[:-1])
    emit(f'| {name} | {x:.12g} | {m} | {100*(1-x/m):.4f}% |')
cross=[list(map(float,s.split())) for s in (here/'crosscheck.log').read_text().splitlines()]
assert len(cross)==12
emit('\nReplaying all hidden target truths with Radau on every span gave maximum absolute differences of '+', '.join(f'{max(c[i] for c in cross):.6g}' for i in (2,3,4))+' for state, gross increments and transformed speed respectively. Long spans used Radau in both runs.')
axes=sorted({a for x in B for a in x['failed']})
families=sorted({x['family'] for x in B[:-1] if x['failed']})
if rewards['strong']==1 or max(len(axes),len(families))<2:
    defects.append(f"Strong baseline scored {rewards['strong']} with {len(axes)} failing axes and {len(families)} failing record families. The frozen workload does not discriminate sufficiently. See B-REPORT.md for the oracle, baseline and threshold comparison.")
emit('\n## Decision\n')
if defects:
    status=dict(status='needs_a_repair',task_id=task,defects=defects,comparison=comparison)
    emit(' '.join(defects)+' Recalibrate the detector noise and missingness against independent controls before release. The public contract leaves the noise scale and dropout density open.')
else:
    assert sum(r==0 for r in rewards.values())==4
    status=dict(status='ready_for_c',task_id=task,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,oracle_verify_sec=timing['oracle'][1],total_hidden_cases=13,wrong_controls_failed=4,independent_oracle_verified=True)
    emit('Ready for C. The strong control failed on '+', '.join(axes)+'. Oracle margins exceed the minimum and are wider than the preferred 15–24% range on several axes.')
(author/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
(author/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
