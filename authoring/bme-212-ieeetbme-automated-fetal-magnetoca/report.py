import json,ast,re
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
grader=(t/'tests/grade.py').read_text()
fresh=(a/'fresh.py').read_text()
assert fresh==grader.replace('SEED = 40913','SEED = 26384119')
def get(name):
    return ast.literal_eval(re.search(name+r' = np.array\((.*)\)',grader)[1])
limits={'pool':get('POOL'),'worst':get('WORST')}
axes=['Position mm','Fetal vector','Maternal vector','Missing field','Maternal events','Fetal increments']
metrics={}
keys=['devA','devB','freshA','freshB']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runtime={}
for k in keys+controls:
    data=(a/(k+'.log')).read_text()
    if data[0]=='{':
        metrics[k]=json.loads(data.splitlines()[0])
    elapsed,peak,rew=data.splitlines()[-3:]
    runtime[k]=(float(elapsed.split()[1])/1e9,int(peak.split()[1])/2**20,float(rew))
    assert runtime[k][2]==(1. if k in keys else 0.)
    assert runtime[k][1]<3072
    if k in keys:assert runtime[k][0]<=120
for x,y in zip(keys[::2],keys[1::2]):
    assert metrics[x]==metrics[y]
lines=[]
def put(s):lines.append(s)
put('''# Role A verification

## Scope and execution

The seed passed the strong-fit gate. The offline CPU task estimates fetal and maternal locations and absolute three-axis magnetic moments in the physical array frame. It extends the paper's synthetic validation to the moving-source model of Supplement 5. The trial generator makes non-planar vector loops with varying PQRST deflections, beat dilation, amplitude and rotation, respiration, drift, channel faults and structured empty-device noise. Each record has twelve one-second blocks at 250 Hz. All 480 cases per suite are independently instantiated. Rates can cross. No patient files, pretrained models, training, accelerator or network are needed. These tests measure performance on defined synthetic distributions and do not validate clinical use.

The fixed driver creates the trimmed upstream InverseSolver with the original ForwardModel and get_whitening_matrix. It calls the submitted solve, evaluates the segmented masked lead field and passes that operator, state and positions to recover. The trusted evaluator separately executes the full-aperture upstream forward_linear on submitted locations to score projections of submitted fetal moments on blind axes. It uses an independent NumPy implementation for truth. The staged worker receives only array inputs through pipes. The driver checks shape and float64 finiteness and the parent enforces source boxes, moment caps and all score ceilings. Only the two core edits are consumed. The parent checks the preserved prefix and immutable modules against digests. This interface check shares the container with the submission and provides no hostile-code sandbox guarantee.

On separate physics probes, maximum absolute discrepancies were 6.11e−16 for masked leads, 2.14e−14 pT for direct temporal fields, 5.23e−12 nA m² for inversion of clean fields and 6.18e−16 for truth scores. A 10% gain change produced 10% relative waveform, increment and field errors. Source exchange failed the fetal metric. See physics.py and physics.log.

The reference uses projected six-variable block Jacobians, temporal penalties, covariance weighting and conditional residual rejection. It then infers a continuous-phase fetal vector template, refits beat-specific timing, dilation and amplitudes under uncertainty and estimates maternal moments by local multiband shrinkage. The operator and regularized inverse implement the core physics. This CPU adaptation replaces the original optimizer and tests crosstalk directly at maternal events. It does not require the paper’s particular correlation penalty. The public Gaussian wave family makes the temporal model explicit without giving fitting instructions.

## Reproducibility

Harbor 0.28.0 parsed the task. Trials used the specified ARM64 dev tag built from environment and direct network-disabled Docker runs with two CPUs, all four thread variables set to 2 and a 3 GiB memory and swap ceiling. The small reference matrix kernels limit internal thread pools to one. The start time includes applying each patch and the verifier. Peak comes from cgroup memory.peak. The smoke check on the original image reported an incomplete inverse, then returned both expected shapes after the patch.

Rebuild the requested dev image, then use `./check.sh nop standalone_bypass decoupled_or_static strong_competent_baseline devA devB freshA freshB` in this directory. Per-run logs preserve unrounded arrays. Seed 40913 is the task suite. During calibration a pilot at 79562017 motivated tightening the worst field and event limits. After the limits were frozen, seed 26384119 independently redrew geometry, loops, motion, noise and faults for every profile. Only the seed differs in fresh.py. Both repeat pairs matched exactly at the regime, pooled and maximum levels.

| Run | Elapsed s | Peak MiB | Reward |
|---|---:|---:|---:|''')
for k,(sec,mib,reward) in runtime.items():
    put(f'| {k} | {sec:.3f} | {mib:.2f} | {reward:.1f} |')
put(f'''
The 600 s verifier allowance is {600/max(runtime[k][0] for k in keys):.2f} times the longest oracle trial. All four clean trials passed the fixed interface, source and physical checks on 480/480 records, with 6/6 pooled and 72/72 regime inequalities. Discrete gates have zero allowed violations. Runtime and memory are resource guards, outside the six error axes.

## Calibration

Each headroom is 100 × (ceiling − measured) / ceiling. Worst uses the largest regime mean for each metric. Relative errors use fractions.

| Lock | Metric | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''')
for lock,cap in limits.items():
    for i,n in enumerate(axes):
        x,y=[metrics[k][lock][i] for k in ('devA','freshA')]
        h,j=[100*(1-z/cap[i]) for z in (x,y)]
        put(f'| {lock} | {n} | {cap[i]} | {x:.8f} | {h:.2f}% | {y:.8f} | {j:.2f}% |')
        print(n,round(h,2),round(j,2))
        assert 15<=h<=24 and 15<=j<=24
put('''
## Controls

The untouched workspace and the external nominal-geometry GLS reconstruction both leave the required inverse unimplemented. The external module is ignored by the driver. Both runs reached the original solve exception. The static control optimized a single six-coordinate pair by whitened variable projection over the record, then inverted and filtered the moments. The strong control uses the same robust, moving two-source localization as the reference, including iterative channel rejection and smoothness. It propagates noise covariance into four-band time-varying Wiener estimates with separate adult and fetal bandwidths. This is a full physical solution. Both numerical controls satisfied the format and physical checks. The temporal fidelity requirement separates the strong control from the reference.

| Control | Reward | Pooled failures | Regimes failing ≥2 axes |
|---|---:|---:|---:|
| nop | 0.0 | interface | — |
| standalone_bypass | 0.0 | interface | — |''')
def failed(row,lock):
    return [name for name,x,c in zip(axes,row,limits[lock]) if x>c]
for k in controls[2:]:
    z=metrics[k]
    count=sum(len(failed(row,'worst'))>=2 for row in z['regimes'])
    put(f"| {k} | 0.0 | {len(failed(z['pool'],'pool'))}/6 | {count}/12 |")
    assert count>=4 and len(failed(z['pool'],'pool'))>=2
put('''
| Control or strong profile | mm | Fetal | Maternal | Missing | Event | Increment | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---|''')
def row(name,x,lock):
    put('| '+name+' | '+' | '.join(f'{v:.7f}' for v in x)+' | '+', '.join(failed(x,lock))+' |')
for k in controls[2:]:row(k+' pooled',metrics[k]['pool'],'pool')
for g,desc in enumerate(['Moderate drift','Deep fetal','Fast lateral','Crossed rates','Weak moving','Four missing channels','Distant maternal','High floor and bursts','Lateral channel loss','Dominant maternal','Strong correlated background','Slow fetal with faults']):
    row(f'{g+1} {desc}',metrics[controls[-1]]['regimes'][g],'worst')
put('''
The development comparison initially found multiband recovery competitive with simple averaging. The final joint waveform fit improved fetal morphology and preserved the strong maternal estimator. A blind frontier-agent trial remains for independent evaluation. Passing the mechanical controls alone does not establish an agent failure rate.
''')
(a/'A-REPORT.md').write_text('\n'.join(lines))
status=dict(status='ready_for_b',task_id=a.name,subdomain='T01_BSP',stack='neuro-signal',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['masked magnetic dipole lead fields','empty-device covariance whitening','moving dual-source localization','absolute vector waveform recovery','unmeasured field projection and maternal event leakage'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
