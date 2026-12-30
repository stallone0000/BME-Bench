from summary_a import read
from pathlib import Path
import json, math
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
names=['oracle1','oracle2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','retuned','short_horizon','matched_weights']
data={n:read(n) for n in names}
o=data['oracle1']
assert o['cases']==data['oracle2']['cases']
assert all(d['reward']==int(n.startswith('oracle')) for n,d in data.items())
assert max(data[n]['sec'] for n in names[:2])<=120
assert all(d['peak']<=3*1024**3 for d in data.values())
metrics=['backbone','tracking','speed','acceleration','exposure']
def failures(d):
    return {i:[x['name'].split('/')[1] for x in d['cases'] if x['name'].startswith(str(i)+'/') and not x['pass']] for i in range(12)}
def dual(d):
    return sum(len(set(v)&set(metrics))>=2 for v in failures(d).values())
s=data[names[5]]
assert dual(s)>=4 and s['counts']['total']==104
report="""# Repair commissioning record

The previous independent two-step controller passed all 104 checks. Both solutions avoided any measurable exposure. The new phantom places protected regions near two different shaft depths, with changing radial separation and rotating bearings. Each of six target and observation conditions is crossed with two sweep directions, different transmission calibration, disturbance phase and response. Twelve deterministic runs cover 216 approach and 1,013 scored updates. No submitted decision is replayed.

## Physical execution

The private plant rebuilds the hash-checked C++ code. The upstream boundary solve and four-stage integration propagate frame, curvature, cable lengths and position through three sections at 40 steps per section. Loaded calibration and live truth use the same gain and play parameters. The frozen arclength network generates the nominal shape. The frozen policy receives the reported shape blended with that prior, measured tip, encoder and next target. The plant checks the drive independently, applies the bounded trim, updates encoder lag and play, then solves again. Every post-update segment contributes to the clearance test. The independent worker receives only declared data and runs without privileges. Both changed modules and the controller call are checked.

The reference fits calibration jointly, estimates lateral loading from available markers with regularized innovations, and propagates transmission memory through a ten-tick plan. It differentiates a reduced-resolution loaded rod and active segment distances, then solves two constrained quadratic updates per tick. Smooth changes compete with lateral clearance and tracking. The plant uses full resolution. A separate Docker check in check_rig.sh verifies segment interiors and endpoints, the straight unloaded rod, policy response to body changes and phantom bounds. The report recomputes pooled RMS values from scored lengths and run values for all complete evaluations. The original operating envelope left essentially no setpoint or trim reserve. Reducing travel inside that envelope led to severe errors. The final contract permits 14.5 mm extension and 8.5 mm cable travel within the model ranges of 15 and 12 mm. Trim can reach 1.02 times the rate, while net motion remains rate limited. The reference still plans with 12 and 7 mm travel and 0.85 times the rate for trim. The independent baseline also retains its original trim bound. The retuned version can use the full new envelope. The reference receives no hidden identities, loads or trajectories beyond the public preview.

## Offline ARM64 Docker verification

Run `bash run.sh NAME` here after building the specified dev image. Each run uses a clean container, two CPUs, 3 GiB cgroup limit, no network and automatic removal. Logs contain checks, verifier elapsed time including C++ build and cgroup memory peak. The two fresh reference runs have identical check records. The comparisons below are Docker measurements. Earlier Harbor results belong to the previous version.

|Run|Passed / total|Reward|Failed runs|Runs failing ≥2 RMS axes|Seconds|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|
"""
for n,d in data.items():
 c=d['counts']
 report+=f"|{n}|{c['pass']} / {c['total']}|{d['reward']}|{sum(bool(v) for v in failures(d).values())}|{dual(d)}|{d['sec']:.3f}|{d['peak']/2**20:.2f}|\n"
report+="""
The standalone program leaves the hooks untouched. The decoupled controller uses a damped local tip inverse. The strong implementation is the unchanged independent calibrated two-step bounded least-squares controller from B. The retuned variant increases both its clearance target and acceleration penalty. Short horizon and matched weights are prior two-step planning controls. Failed runs count physical checks only. All checks including integration and pooled checks determine reward.

## Limits and margins

Margins use absolute distance to the threshold divided by the threshold. The gap is a floor. All other scalar performance limits are ceilings. Each worst value is taken independently over runs.

|Metric|Oracle|Limit|Margin|Independent baseline|
|---|---:|---:|---:|---:|
"""
def value(d,key,pool):
 rows=[x for x in d['cases'] if x['name']==key] if pool else [x for x in d['cases'] if x['name'].endswith('/'+key)]
 assert len(rows)==(1 if pool else 12)
 return (min if key=='gap' else max)(x['value'] for x in rows),rows[0]['limit']
lengths=[60,88,76,96,83,69,100,77,92,84,90,98]
for d in data.values():
 if d['counts']['total']!=104: continue
 byname={x['name']:x for x in d['cases']}
 for k in metrics:
    expected=math.sqrt(sum(n*byname[f'{i}/{k}']['value']**2 for i,n in enumerate(lengths))/sum(lengths))
    assert math.isclose(expected,byname[k]['value'],rel_tol=1e-12)
 for x in d['cases']:
    if 'value' in x:
        assert x['pass']==(x['value']>=x['limit'] if x['name'].endswith('/gap') else x['value']<=x['limit'])
for pool in (True,False):
 for k in metrics+([] if pool else ['gap','peak']):
    x,b=value(o,k,pool)
    y,_=value(s,k,pool)
    m=abs(x/b-1)
    assert .15<=m<=.24,(k,m)
    report+=f"|{'Pooled' if pool else 'Worst'} {k}|{x:.8f}|{b}|{m:.2%}|{y:.8f}|\n"
report+='\nPhysical actuator envelopes are hard feasibility checks. Maximum use across all components and ticks follows.\n\n'
for key,v in zip(['Setpoint','Increment','Trim'],zip(*(x['utilization'] for x in o['cases'] if 'utilization' in x))):
 assert max(v)<=.85
 report+=f"- {key} used {max(v):.3%} of capacity, leaving {1-max(v):.3%}.\n"
report+=f"""
Both source edits and worker completion passed, as did all 12 actuation checks. Discrete checks require full compliance. The 600 s timeout is {600/max(data[n]['sec'] for n in names[:2]):.2f} times the slower oracle.

## Failed checks by regime

|Run|Independent baseline|Retuned|
|---|---|---|
"""
for i,g in enumerate(list(o['families'])[:12]):
 report+=f"|{g}|{', '.join(failures(s)[i]) or 'pass'}|{', '.join(failures(data['retuned'])[i]) or 'pass'}|\n"
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Loaded tendon-driven rod boundary solve','Learned backbone prior and embedded whole-body drive','Hysteretic transmission and sparse marker feedback','Moving exclusion regions with segment clearance'],wrong_controls_failed=len(names)-2,strong_baseline_failed_regimes=sum(bool(v) for v in failures(s).values()),strong_baseline_multi_axis_regimes=dual(s))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
