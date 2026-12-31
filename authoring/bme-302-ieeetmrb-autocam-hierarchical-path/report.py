import ast,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
spec=json.loads((root/'seed_spec.json').read_text())
t=root.parent.parent/'tasks'/spec['task_id']
params={s.targets[0].id:ast.literal_eval(s.value.args[0]) for s in ast.parse((t/'tests/verify.py').read_text()).body if isinstance(s,ast.Assign) and s.targets[0].id in ['WORST','POOL']}
def readlog(name):
    lines=(root/(name+'.log')).read_text().splitlines()
    return {k:list(map(float,next(s for s in lines if s.startswith(k+' ')).split()[1:])) for k in ['pooled','worst']} | {'guards':ast.literal_eval(lines[-4][7:]),'groups':[list(map(float,l.split()[2:])) for l in lines if l.startswith('group ')],'sec':float(lines[-3].split()[1]),'mem':int(lines[-2]),'reward':lines[-1]}
runs={k:readlog(k) for k in ['dev1','dev2','stress1','stress2']}
for n in ['dev','stress']:
    for key in ['pooled','worst','groups','guards']:
        assert runs[n+'1'][key]==runs[n+'2'][key]
assert all(r['reward']=='1.0' and r['sec']<=120 and r['mem']<3*1024**3 for r in runs.values())
bad=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
assert all((root/(s+'.log')).read_text().strip().endswith('0.0') for s in bad)
strong=readlog(bad[-1])
def fails(row):
    return sum(v>cap for v,cap in zip(row,params['WORST']))
double=[i for i,row in enumerate(strong['groups'],1) if fails(row)>=2]
assert len(double)>=4
f=open(root/'A-REPORT.md','w')
def out(*a):print(*a,file=f)
out("""# Role A validation

## Execution and scope

The supplied ARM64 checkout contains implementable numerical source. The hardware loop depends on ROS, PyKDL and an absent motion package. This task isolates its constrained camera tracking experiment on a six-axis pivoting arm with an ideal spherical wrist and a rigid pickup. It uses simulated kinematic and optical observations. It does not reproduce the commercial manipulator, participant study, PID servo or live camera video.

The protected TrackingCost prefix comes from costComputation.py and runs the upstream transforms, angle, distance, absolute level, wrist displacement and three Huber terms for every true endpoint. The geometric cross products and pickup inverse run in geometry.py. The adapted simulator initializes those same costs from estimated poses before dispatching trajectory IK. Prefix and module hashes are checked before execution. A child imports the two extended modules and sees complete sensor arrays. The parent imports only fixed code, replays the joints, and checks 23,296 scored endpoints and 93,184 interpolated samples including endpoints. A standalone solver gets no entry point. This separation guards scoring from accidental mutation. It is not a security sandbox against hostile root code.

The independent audit.py cross-checks the five scored quantities against direct vector equations on a random off-trajectory pose sequence.

Each of 13 regimes has 16 eased wire traversals, with independent seed streams per regime and clip. Profiles vary lateral extent, depth, elevation, azimuth, pitch, tempo, protected roof height, flex, outage length and speed-modulated port vibration together. The two modalities have different failure modes including changing queue depth, false optical detections and biased tool poses. Hidden geometry and sensing use the same generator for both suites. Stress changes the seed, resampling trajectory phase, flex, timing, noise, visibility and false detections. Profiles and score caps remain fixed.

The reference compares local cross-stream differences to estimate two delay segments. A robust second-difference fit estimates slowly varying registration errors. The trajectory stage repeatedly linearizes camera errors and signed clearance in normalized joint space and solves sparse constrained quadratic programs over the entire clip. Intermediate box supports were necessary because endpoint-only clearance admitted corner cuts in development. After seven passes it allows extra corrections on clips with larger horizon residuals. Joint speed and acceleration couple the full sequence. The solver trades view and range against the nominal geometric placement and acceleration. The evaluation uses independent true geometry throughout.

## Measured margins

Margin is 100 × (limit − value) / limit. Worst is the largest regime result on each axis separately. Raw logs retain full precision. Physical guards are hard pass/fail requirements with no margin target.

| Lock and metric | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|""")
for lock in ['pooled','worst']:
    for name,cap,x,y in zip(['aim deg','range mm','horizon deg','acceleration fraction','placement'],params['POOL' if lock=='pooled' else 'WORST'],runs['dev1'][lock],runs['stress1'][lock]):
        out(f'| {lock} {name} | {cap} | {x:.7g} | {100*(1-x/cap):.2f}% | {y:.7g} | {100*(1-y/cap):.2f}% |')
        assert all(.15<=1-v/cap<=.24 for v in (x,y)),(name,cap,x,y)
out("""
| Clean run | Reward | Guard violations | Regimes passed | Verifier s | Timeout factor | Container peak MiB |
|---|---:|---:|---:|---:|---:|---:|""")
for k,r in runs.items():
    out(f"| {k} | {r['reward']} | 0 | 13/13 | {r['sec']:.3f} | {600/r['sec']:.2f}× | {r['mem']/2**20:.2f} |")
out("""
Guard values below are maximum signed residuals. All must be at most 1e-8. Speed and acceleration use fractional excess over the limit, joint bounds use native joint units, side is dimensionless, and Cartesian residuals are in metres. No loss of visibility or forbidden contact occurred at the sampled instants.

| Guard | Dev | Fresh |
|---|---:|---:|""")
for key,value in runs['dev1']['guards'].items():
    out(f"| {key} | {value:.8g} | {runs['stress1']['guards'][key]:.8g} |")
out("""
All numerical results including guard extrema matched exactly between repetitions of each suite. Container peaks use cgroup memory.peak. CPU only, zero GPU allocation. All controls ran through tests/test.sh in fresh containers. The private run.sh mounts the solution, controls and tests read-only with network disabled, 2 CPUs, a 3 GiB hard memory limit and four thread caps of 2. The base image supplies every dependency. Harbor loaded task.toml successfully. The six-row interface fixture passed with the reference.

## Negative controls

| Control | Reward | Observed outcome |
|---|---:|---|
| nop | 0.0 | No estimate implementation |
| standalone_bypass | 0.0 | Separate working planner passes its own interface smoke, untouched upstream estimate fails |
| decoupled_or_static | 0.0 | Per-frame analytic IK with bounded steps fails all pooled metrics and acceleration, floor, box, proximity and field-of-view guards |
| strong_competent_baseline | 0.0 | Passes every guard, fails pooled aim and horizon |

The strong control uses robust clock segmentation, iteratively reweighted spline drift correction, a distance-preserving upper-face projection, closed-form pivot and wrist IK, a full-clip constrained differential IK projection and a second task-space linearization with repeated safety corrections. It uses the same task-space and acceleration scales as the reference. The table lists the baseline's own scores. Counts use the per-regime ceilings.
""")
out('Two simultaneous failures occurred in regimes '+', '.join(map(str,double))+'.')
out("""
| Regime | Aim | Range | Horizon | Acceleration | Placement | Failed axes |
|---|---:|---:|---:|---:|---:|---:|""")
for i,row in enumerate(strong['groups'],1):
    out('|',i,'|',' | '.join(f'{v:.7g}' for v in row),'|',fails(row),'|')
for name in bad[-2:]:
    out('\nPooled '+name+' in table order was '+', '.join(f'{x:.8g}' for x in readlog(name)['pooled'])+'.')
out('\nCalibration included a separate pilot reroll (2006993568). Worst-regime variation motivated extra IK passes and averaging the viewing angle in degrees as in the paper. A second pilot (3976343190) showed sensitivity to drift during outages. Added a thirteenth regime with speed-dependent high-frequency port vibration to exercise noise rejection separately from slow drift. The final validation used a new seed drawn after freezing the ceilings. Dev seed 30021. Fresh '+next(l for l in (root/'stress/verify.py').read_text().splitlines() if l.startswith('SEED ='))+'. No frontier agent was evaluated in this authoring pass.')
f.close()
status=dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['registered tool and optical ring pose estimation','remote-center six-joint camera inverse kinematics','sampled workspace clearance and bounded joint dynamics','robust geometric camera tracking costs'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(double),strong_baseline_any_axis_failed_regimes=sum(fails(row)>0 for row in strong['groups']))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
