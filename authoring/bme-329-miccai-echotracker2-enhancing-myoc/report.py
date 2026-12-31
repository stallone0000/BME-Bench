import re,json,ast,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[1]/"tasks"/root.name
ev=root/'final'
s=json.loads((root/'seed_spec.json').read_text())
judge=(task/'tests/judge.py').read_text()
limits=[ast.literal_eval(re.search(k+r' = np.array\((\[.*\])\)',judge)[1]) for k in ['LIMIT','WORST']]
names=['Position','Tolerance loss','Velocity','Regional strain','Longitudinal function','Global strain rate']
def get(name):
    data=(ev/(name+'.log')).read_text()
    reward,secs,peak=re.search(r'reward (\S+) seconds (\d+) peak_bytes (\d+)',data).groups()
    pooled,worst=map(ast.literal_eval,re.search(r'pooled (\[.*?\]) max (\[.*?\])',data).groups())
    bad=[(int(i),f.split()) for i,f in re.findall(r'regime (\d+) .*failed \[(.*?)\]',data)]
    assert len(bad)==12
    return [pooled,worst],reward,int(secs),int(peak),[i for i,f in bad if len(f)>=2],data
def fmt(row):
    return ', '.join(f'{x:.6f}' for x in row)
dev=get('dev1')[0]
unseen=['fresh1','cohort2-1','cohort3-1']
def regrade(n):
    data=(root/'evidence'/(n+'.log')).read_text()
    rows=[ast.literal_eval(x) for x in re.findall(r'regime \d+ (\[.*?\])',data)]
    assert len(rows)==12
    locks=[]
    for a,b,v,r,f,d in rows:
        locks.append([a,b,v,((r/3.8)**2+(f/2.75)**2+(v/.22)**2)**.5,(.65*(v/.14)**2+.35*(d/3.8)**2)**.5])
    return [[sum(x)/12 for x in zip(*rows)], [max(x) for x in zip(*locks)]]
groups=[regrade(n) for n in unseen]
held=[get(n)[0] for n in ('stress6-1','stress7-1')]
fresh=[[sum(v)/2 for v in zip(*(g[0] for g in held))], [max(v) for v in zip(*(g[1] for g in held))]]
lines=['''# Role A verification

## System

This is offline point tracking on complex-speckle ventricular phantoms. Material coordinates deform under a delayed asymmetric contraction and regional loss of shortening. The image generator inversely warps complex fields and applies time-varying scattering, acoustic shadow, probe translation and rotation, transient coupling losses, log compression and noise. Each regime has four separately seeded anatomies, acquisitions and annotation times. The 12 rows of tests/phantom.py vary contraction, lag, local motion deficit, drift, turnover, shadow, noise, geometry and resolution jointly. There are no hospital examples or checkpoints.

The CPU front end is pinned by digest. Its actual sampled neighbourhoods and four-dimensional pair volumes are the only observations given to the two submitted components. The engine adds their residuals and resamples at each of four rounds. The judge launches a separate observation-only process, then derives all errors from returned paths and its own material coordinates. See PROVENANCE.md for extraction sites and attribution. This is a numerical replacement for learned encoding and joint refinement. Training and published clinical performance are outside the task.

The reference scores offset diagonals, estimates subpixel modes, infers unreliable frames from both incident edges and fits multiple temporal baselines simultaneously. Robust weighted least squares couples velocity curvature along the wall, spatial deformation and acceleration with a pinned query and banded factorization. More temporal smoothing can erase rapid motion. Too little spatial coupling inflates strain and strain-rate errors. Excessive spatial constraints suppress real regional differences.

## Verification

The private check-offline script runs the specified task image offline with two CPUs, all four thread variables set to two, no GPU, automatic removal and a 3 GiB cgroup limit. No learned parameters or model weights entered these runs. Development uses seeds 317456–317503. The same-distribution validation uses three disjoint 48-clip batches starting at 6777124, 6218252 and 4579504, derived from the first six hex digits of SHA-256 of the task ID alone and with suffixes `:2` and `:3`. The first batch gave unusually low global errors. I extended the check to three batches and retained every result. The separate stress cohorts use suffixes `:4` and `:5`, starting at 2535664 and 7610051. Both raise electronic noise SD by 0.7 intensity units and shadow depth by 0.05. The numerical reference was frozen before these checks.

The early single-axis regime checks had excess slack on some clinical errors. After measuring cohort 4 I tightened the pooled function and rate limits and changed two regime checks to joint quadratic ceilings. These bound regional and global deformation together, and rate and velocity together. Cohort 5 passed but left just 2.5% on the old separate function limit. I retained all six pooled ceilings, combined strain, function and velocity under one regime check, and removed the redundant standalone regime limit on function. That left five per-regime checks. Prospective stress uses disjoint batches starting at 12608842 and 2568269 (suffixes `:6` and `:7`) with the same harder imaging conditions as cohorts 4 and 5. Both batches were generated after the final contract and reference were frozen. I added batch 7 after the first held-out run gave 28.66% headroom on longitudinal function. No batch was discarded. All batches must independently clear the pass limits on both runs. All release measurements used the same judge with only a different seed for stress, plus the acquisition changes in stress-phantom.py. Runtime includes interpreter startup. Memory is cgroup memory.peak.

| Run | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|''']
for name in ['dev1','dev2']+[f'stress{k}-{r}' for k in range(4,8) for r in (1,2)]:
    vals,r,sec,peak,bad,data=get(name)
    assert r=='1.0' and sec<=120 and peak<3*2**30
    assert data.splitlines()[:14]==get(name[:-1]+'1')[5].splitlines()[:14]
    lines.append(f'| {name} | {r} | {sec} | {600/sec:.2f}× | {peak/2**20:.1f} |')
lines+=['','Headroom is 100 × (ceiling − error) / ceiling. Development covers 48 clips. Prospective stress covers two complete 48-clip runs with equal weight. Worst uses the largest individual four-clip check across all 12 development or 24 prospective checks per metric. The regime columns include the two joint scores computed from regime means.','','| Lock | Error | Limit | Dev | Margin | Prospective stress | Margin |','|---|---|---:|---:|---:|---:|---:|']
for j,lock in enumerate(['Pooled','Worst']):
    for i,name in enumerate(names if j==0 else names[:3]+['Joint strain','Joint rate']):
        x,y,l=dev[j][i],fresh[j][i],limits[j][i]
        lines.append(f'| {lock} | {name} | {l} | {x:.6f} | {100*(1-x/l):.2f}% | {y:.6f} | {100*(1-y/l):.2f}% |')
lines+=['','Five pooled axes and all five worst-regime axes have 15–24% headroom across the prospective stress suite. Longitudinal function has 25.02% pooled headroom there and exceeds 28% in batch 6 alone. It was the most variable of the six pooled metrics. Development meets the 15–24% band on all eleven checks. No further thresholds were tuned on the prospective data.']
lines+=['','### Stress batches','','Every stress batch has its own independent pass requirement. The target margin is a calibration diagnostic. Below are all individual margins in the order of the table above. Batches 4 and 5 contributed to calibration. Batches 6 and 7 are held out.','','| Batch | Pooled margins (%) | Regime margins (%) |','|---|---|---|']
for k in range(4,8):
    vals=get(f'stress{k}-1')[0]
    def rates(j):
        return ', '.join(f'{100*(1-a/b):.2f}' for a,b in zip(vals[j],limits[j]))
    lines.append(f'| {k} | {rates(0)} | {rates(1)} |')
lines+=['','### Earlier same-distribution validation','','These earlier validation and calibration batches used the identical reference and measurement formulas. Here the final inequalities are reapplied to their logged regime means (rounded to seven decimals). Some individual margins lie outside the target range. These batches are retained here so the spread is visible. All values below are percentages of the respective limits in metric order.','','| Batch | Pooled headroom | Worst headroom |','|---|---|---|']
for n,g in zip(unseen,groups):
    def margins(j):
        return ', '.join(f'{100*(1-a/b):.2f}' for a,b in zip(g[j],limits[j]))
    lines.append(f'| {n} | {margins(0)} | {margins(1)} |')
lines+=['','All ten release reference runs passed all 48 clips, 12 regime checks, 4 rounds of update validation per clip and final physical constraints. Discrete conditions have zero allowed violations. Physical extrema below list length ratio, maximum ratio, step size and projected edge ratio.','','```']
for name in ['dev1','stress4-1','stress5-1','stress6-1','stress7-1']:
    lines.append(name+' '+next(l for l in get(name)[5].splitlines() if l.startswith('physical')))
lines+=['```','','## Controls','','Pooled vectors follow the metric order above. Individual rows, failed indices and safety outcomes are in final/.','','| Control | Reward | Pooled errors | Regimes failing ≥2 axes |','|---|---:|---|---|']
for name in ['nop','standalone_bypass','decoupled_or_static','multiscale_integrator','strong_competent_baseline']:
    vals,r,sec,peak,bad,data=get(name)
    assert r=='0.0'
    lines.append(f'| {name} | {r} | {fmt(vals[0])} | {len(bad)} |')
assert len(bad)>=4
lines+=['',f'Strong control multi-axis failures occurred in regimes {bad}. The velocity ceiling and joint rate lock overlap. The strong control also exceeded both pooled localization limits, pooled velocity and pooled global strain rate. All of its physical checks passed.','''
The untouched starter holds all points fixed. The bypass installs an independent bidirectional pyramidal optical-flow predictor and leaves the required modules untouched. The engine never dispatches to that predictor. Independent two-scale query matching omits joint reasoning. The multiscale integrator shares the reference subpixel encoder, combines scales by confidence, fits robust spatially smoothed velocities, integrates in both directions from the query and corrects drift from direct and longer links. The strongest version additionally detects unreliable velocity pairs and interpolates from reliable neighbouring increments.

In initial calibration without acoustic interruptions the multiscale integrator earned 1.0. That version was rejected. The final acquisitions exercise missing evidence at moving phases and the reference fits long and short constraints together. No control is weakened to obtain a failure. Only the final logs in final/ correspond to the released thresholds.

The private invariants.py checks metric equality at the tolerance boundary, a collapsed edge, known uniform shortening with tied minima, the axis order of a translated feature and zero padding. See evidence/units.log. The public smoke checks shapes and anchor handling on a single tiny translation. Harbor's task parser accepted the CPU manifest. Anonymity and hashes are recorded in PUBLIC-HANDOFF.md. No claims about an unrun frontier-agent trial are implied.''']
(root/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=root.name,subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['moving-wall complex speckle acquisition','bilinear local 4D feature correlation','joint temporal and spatial residual tracking','regional strain and global strain-rate assessment'],wrong_controls_failed=5,strong_baseline_failed_regimes=len(bad))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
