import re,ast,json
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
grader=(t/'tests/grade.py').read_text()
def read(name):
    s=(a/'results'/(name+'.log')).read_text()
    d={row.split()[0]:row.split()[1:] for row in s.splitlines() if row.strip()}
    assert 'reward' in d
    if 'mean' in d:
        for key in ('mean','worst'):
            d[key]=list(map(float,d[key]))
        d['groups']=[line.split()[2:7] for line in s.splitlines() if line.startswith('group ')]
    return d
limits=[ast.literal_eval(re.search(key+r'=np.array\((.*)\)',grader)[1]) for key in ('POOLED','WORST')]
dev,fresh=[[read(k+'-final'+i) for i in ('1','2')] for k in ('dev','fresh')]
for runs in (dev,fresh):
    assert runs[0]['mass']==runs[1]['mass']
    for run in runs:
        assert run['reward']==['1.0'] and float(run['elapsed'][0])<120 and int(run['peak'][0])<=3*1024**3
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
ctrl=[read(k+'-final') for k in controls]
assert all(c['reward']==['0.0'] for c in ctrl)
assert all(a>b for a,b in zip(ctrl[3]['mean'],limits[0]))
miss=[sum(float(v)>lim for v,lim in zip(row,limits[1])) for row in ctrl[3]['groups']]
count=sum(m>=2 for m in miss)
assert count>=4
lines=['''# Role A engineering report

## Scope and source integration

The task is mechanistic cardiovascular identification under measurement corruption. The complete scalar residual can execute offline even though the original fitting scripts cannot run unchanged. The source and citation map is in PROVENANCE.md. No patient data, model weights, external licensed solver or GPU is required.

The build consumes 143 retained, nonblank lines directly from dXdTDAE.m. The emitter produces the actual C++ residual and observable operator used in both the clean replay and candidate engine. The four geometric constraints couple left and right cap volume to septal force equilibrium. Three contractile states affect wall stress and ventricular pressure. Pressure-dependent valve flows couple the ventricles through the atria, venous return and arterial load. The eight compartment rates sum to zero. The same 11 recovered modifiers affect a second beat after simultaneous changes to rate and two vascular resistances.

The solver supplies the singular mass time step and the fitting module inside that pipeline. A frozen state and a nominal vector are the only starter behavior. For each fit the worker requires a compiled-model call, then obtains 192 frames from the submitted step. The verifier separately rebuilds the locked equations and reference step, validates the submitted trajectory at the fitted parameters, checks state signs and conserved blood volume, and scores the trusted replay against hidden truth. The fit worker gets observations only. Its read access excludes the tests, reference and solution. Docker retains the root default for Harbor.

An independent scalar-expression check (audit_model.py and results/translation.log) compared all 15 interval residuals and 16 outputs on 2,304 frames spanning all profiles. Maximum absolute residual was 1.994e−9 or less and observable disagreement was below 1.49e−11. Both the starter and solution passed the single interface smoke.

## Identification and calibration

The reference uses an implicit right-end solve with pivoted Newton corrections. It fits bounded natural-log factors and three instrument offsets and slopes, using local perturbations of the full dynamics. The update eliminates within-channel calibration coefficients and shared gate motion with block linear algebra. It compares possible paired zero-shift intervals while accounting for two influential impulse samples per row, drops missing gates, and repeats robust relinearization. The fit uses only public case fields.

An early jump-based control tracked the pilot closely. The final acquisition separates clock groups from pairs sharing sensor zero faults and includes shared motion, missing gates and two impulses per row. The 28-case calibration batches left too little margin in the worst stress regime. Increasing to 40 cases per regime reduced sampling variation. The development seed is 312904, auxiliary calibration seed 791063159 and independent validation seed 624885304. The solver was fixed before independent validation. After the first validation we tightened the per-regime pressure ceiling from 0.427 to 0.421 and fixed cleanup of failed workers. Both suites were rerun twice against final grading. No cases were removed. These are engineering targets on synthetic phantoms, with no clinical validation implied.

## Dual limits

Headroom is 100 × (limit − error) / limit. Each worst value is the maximum of 12 individual regime means on that axis. Exact metrics and unrounded results are in the logs.

| Lock | Axis | Limit | Development | Headroom | Independent | Headroom |
|---|---|---:|---:|---:|---:|---:|''']
for typ,lim in zip(('mean','worst'),limits):
    for key,b,d,h in zip(['log parameters','pressure','volume','flow','stress'],lim,dev[0][typ],fresh[0][typ]):
        row=f'| {typ} | {key} | {b} | {d:.7f} | {100*(1-d/b):.2f}% | {h:.7f} | {100*(1-h/b):.2f}% |'
        print(row)
        assert all(15<=100*(1-v/b)<=24 for v in (d,h))
        lines.append(row)
lines+=['''
All 480 fits in each run used the model, met bounds, finiteness and positivity, and passed all 192-frame replay and mass checks. Binary requirements have zero allowed failures. The replay tolerance is 2e−4 in native units, the mass tolerance 1e−5 mL. These are numerical invariants and are excluded from performance margin calibration.

| Suite | Run | Reward | Seconds | Timeout factor | Peak MiB | Max mass drift (mL) | Max replay difference |
|---|---:|---:|---:|---:|---:|---:|---:|''']
for name,runs in [('Development',dev),('Independent',fresh)]:
    for i,d in enumerate(runs,1):
        sec=float(d['elapsed'][0])
        lines.append(f"| {name} | {i} | 1.0 | {sec} | {600/sec:.2f}× | {int(d['peak'][0])/2**20:.2f} | {d['mass'][0]} | {d['mass'][2]} |")
lines+=['','The SHA-256 over every returned log parameter, state and observable was identical across the two runs within each suite.','',f"* Development `{dev[0]['mass'][-1]}`",f"* Independent `{fresh[0]['mass'][-1]}`",'''
## Negative controls

The standalone control estimates from signed flow and pressure summaries without the engine. The static control uses the full accurate step with a single nominal sensitivity matrix, bounded robust ridge updates and nominal clocks. The strong control uses the same accurate step, full nonlinear perturbations, clock registration, all calibration modes, joint motion elimination, bounded robust reweighting, spike rejection and repeated paired shift detection by opposite signed edge contrasts with gap interpolation. It passes replay and physical checks. It loses accuracy when missing frames and impulsive errors disrupt those contrasts.

| Control | Reward | Pooled log | Pressure | Volume | Flow | Stress | Failure |
|---|---:|---:|---:|---:|---:|---:|---|''']
for k,c in zip(controls,ctrl):
    values=' | '.join(f'{v:.7f}' for v in c['mean']) if 'mean' in c else '— | — | — | — | —'
    cause='all five pooled limits and regime limits' if 'mean' in c else 'no model call in fit'
    lines.append(f'| {k} | 0.0 | {values} | {cause} |')
lines+=['',f'The strong control missed two or more individual ceilings in {count} of 12 regimes. Below are its mean errors and number of failed axes.','',
        '| Regime | Log | Pressure | Volume | Flow | Stress | Misses |','|---|---:|---:|---:|---:|---:|---:|']
for i,(name,row,n) in enumerate(zip(['mixed reference load','weak LV activation','weak RV activation','stiff LV and restricted filling','pulmonary vascular load','dual AV regurgitation','pericardial loading','semilunar reflux','rapid rhythm','aortic and mitral obstruction','bilateral stiffness','combined low activation and reflux'],ctrl[3]['groups'],miss)):
    lines.append(f'| {i} {name} | '+' | '.join(row)+f' | {n} |')
lines+=['''
## Reproduction

From the benchmark root build the environment with the exact development tag, then use the private verify.sh driver. It uses disposable network-disabled ARM64 containers with two CPUs and a 3 GiB memory limit, mounts the solution and verifier separately and changes only the suite seed for independent runs. The logs record verifier elapsed time and container cgroup memory. The 600 s Harbor timeout exceeds four times the slowest oracle verification. The results establish separation from the tested controls. A blind agent trial remains for Role B.

```bash
id=bme-178-npjdigitalme-identification-of-dig
docker build -t bmebench-a-$id:dev tasks/$id/environment
authoring/$id/verify.sh dev-final1 dev-final2 fresh-final1 fresh-final2 nop-final standalone_bypass-final decoupled_or_static-final strong_competent_baseline-final
docker rmi -f bmebench-a-$id:dev
```
''']
(a/'A-REPORT.md').write_text('\n'.join(lines))
s=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['Nonlinear three-wall volume and force equilibrium','Contractile dynamics and pericardial pressure','Regurgitant valve flow and closed-loop compartment conservation','Multimodal inverse identification and changed-load prediction'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
