from check import a,t,record,cap
import json,re,hashlib
names = ['θ (°)','log stiffness','σ (kPa)','delay (ms)','η (Pa s)','transfer (kPa)']
def log(run):
    return a/'runs'/(run+'.log')
def metrics(run):
    return record(log(run))
def perf(run):
    raw = log(run).read_text()
    tm,peak = re.search(r'seconds ([0-9.]+) peak bytes (\d+)',raw).groups()
    return float(tm),int(peak)
def render(v):
    return ' | '.join(f'{z:.7g}' for z in v)
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=['devA','devB','freshC','freshD']
for run in controls+runs:
    assert log(run).read_text().splitlines()[-1]==('0.0' if run in controls else '1.0'),run
for x,y in [('devA','devB'),('freshC','freshD')]:
    assert metrics(x)==metrics(y) and metrics(x)['passed']
for run in runs:
    tm,peak=perf(run)
    assert tm<=120 and peak<=3*1024**3
baseline=metrics(controls[-1])
def bad(r):
    return [[i for i,(v,l) in enumerate(zip(row,cap[1])) if v>l] for row in r['cases']]
failed=sum(len(row)>=2 for row in bad(baseline))
assert failed>=4 and sum(x>y for x,y in zip(baseline['pooled'],cap[0]))>=2
lines=['''# Role A validation

## Scope

The seed passes the strong-fit gate at the material-point level. The upstream solver participates in the paper. Full distributed FE assembly requires libraries absent from this ARM64 base. A prescribed affine motion makes the continuum constitutive subproblem directly measurable. The benchmark uses two bonded myocardial plies, a transmural normal, fiber and sheet tension switches, viscous Green strain rate and delayed contractile kinetics. Thickness weighting mixes the two responses before sensor corruption. This is an inverse extension under imposed deformation. It does not simulate the chambers, determine pressure or claim clinical validation.

The private source map is in PROVENANCE.md. MIT notices travel in tests/NOTICE. Only the two edited modules enter the verifier worker. The verifier imports the hash-pinned kernel prefixes in its own process. It calls the upstream kinematics and material operators to synthesize the measured response, to check every submitted transfer stress against the submitted parameters and to produce the independent clean target. Symmetric complex perturbations differentiate the actual energy. Thus the forward check and the oracle use different derivatives. Activation updates follow the retained upstream scalar step. The probe in runs/probe checks a zero-strain preactivation state, determinant, trace of volumetric rate, parameter endpoints, stress and nine sensitivity columns.

Each suite contains 12 batches of 160 independent samples. There are 384,000 measured material frames and 307,200 unseen transfer frames per suite. Regime indices below are zero based.

|Index|Principal challenge|
|---|---|
|0|Mixed contraction with moderate zero shifts|
|1|Tripled stiffness and high contractility|
|2|Stiff material, weaker activation, steep fiber angles|
|3|Compliant layers under strong contraction|
|4|Shallow angles, broad asynchrony and missing samples|
|5|Close timings and frequent zero changes|
|6|Gross errors and gaps near relaxation|
|7|Steep angles and scattered dropout|
|8|Compliant weak contraction and spikes|
|9|Shallow stiff layers with close delays|
|10|Elevated zero wander, moderate activation|
|11|Broad delays, wandering offsets, relaxation dropout and resets|

## Identification

The solution differentiates the entire switched energy, including the dependence on fiber rotation. It propagates tension and shifted copies for time sensitivities. A bounded joint fit eliminates per-channel affine nuisance terms, models innovations over valid observation intervals, checks competing assignments of contraction timing and refines with local estimates of noise intensity. These mechanisms separate offsets from viscosity, constrain angle and contractility jointly and keep the two timing histories distinguishable during dropout. The separate motion tests the fitted constitutive behavior away from the observed path.

## Calibration and reproducibility

Development used seed 332567. A preliminary check on 79311117 passed with a 14.90% pooled stiffness margin and narrow extreme-case margins. That check became calibration data. Limits were adjusted before the independent run below. On successful held-out verification the worst angle ceiling alone was tightened from 0.313 to 0.304 degrees (1.24 times the development maximum, rounded). This reduced excess headroom. No algorithm, fixture or pooled limit changed after opening the held-out suite. No test coupon parameters are passed to identification. Both suites redraw all tissue, motion and interference using the same regime families. The held-out test is a seed generalization check, not evidence about new types of instrumentation.

|Run|Seed|Seconds|Peak MiB|600 s / time|Maximum replay error (kPa)|Reward|
|---|---:|---:|---:|---:|---:|---:|''']
seed=re.search(r'verify.py (\d+)',(a/'gate.sh').read_text()).group(1)
for run in runs:
    sec,peak=perf(run)
    st='332567' if run.startswith('dev') else seed
    lines.append(f"|{run}|{st}|{sec:.3f}|{peak/2**20:.2f}|{600/sec:.2f}×|{metrics(run)['replay']:.4g}|1.0|")
lines += ['','The two runs of each suite have identical numerical records, including per-regime values and maximum replay error. Time and cgroup peak memory are operational observations. CPU only, network disabled, 3 GiB cgroup, two CPUs, all four thread variables at two. See trial.sh and gate.sh. The installed Harbor 0.28.0 Task loader accepted the task and resolved both timeouts (runs/schema). Direct Docker checks executed tests/test.sh. The independent run invokes the same verifier with a separate seed.','',
'Headroom is 100 × (1 − error / limit). Worst means the largest of 12 within-regime means on that axis. Every pooled and worst value is independently required.','',
'|Lock|Error|Limit|Dev|Margin|Unseen|Margin|','|---|---|---:|---:|---:|---:|---:|']
for k,L in zip(('pooled','worst'),cap):
    for i,name in enumerate(names):
        x=metrics('devA')[k][i]
        y=metrics('freshC')[k][i]
        h,j=[100-100*z/L[i] for z in (x,y)]
        assert 15<=h<=24 and 15<=j<=24,(name,h,j)
        lines.append(f'|{k}|{name}|{L[i]}|{x:.7g}|{h:.2f}%|{y:.7g}|{j:.2f}%|')
lines += ['','Hard checks are categorical. Both suites passed 12/12 source and output interfaces, 1,920/1,920 physical parameter rows within bounds, and 921,600/921,600 stress entries within 1e-6 kPa. The replay tolerance checks numerical identity and is separate from the six accuracy limits.','',
'## Controls','','|Control|Reward|Failure|Seconds|','|---|---:|---|---:|']
for run in controls:
    r=metrics(run)
    if r:
        cause=f"{sum(x>y for x,y in zip(r['pooled'],cap[0]))}/6 pooled, {sum(bool(row) for row in bad(r))}/12 regimes, {sum(len(row)>=2 for row in bad(r))}/12 on multiple axes"
    else:
        assert 'constitutive replay' in log(run).read_text()
        cause='Constitutive replay in first batch'
    lines.append(f'|{run}|0.0|{cause}|{perf(run)[0]:.3f}|')
lines += ['','The standalone control runs the complete estimator in a separate package on an independent sample and leaves both graded modules untouched. The single-stage control fits all parameters with a robust affine zero model but no dynamic drift estimator. The strong control shares the full nonlinear stress, sensitivities, constrained joint fit, two delay assignments and gap-aware robust innovations with the oracle. It further estimates a robust scale per coupon and channel and refits using Cauchy weights. It lacks time-local noise tracking. Both numerical controls passed physical replay. No deliberate output damage or timeout is used.','',
'|Run|'+ ' | '.join(names)+'|','|---|---:|---:|---:|---:|---:|---:|']
for run in controls[2:]:
    lines.append(f"|{run} pooled|{render(metrics(run)['pooled'])}|")
for i,row in enumerate(baseline['cases']):
    lines.append(f'|Strong {i}|{render(row)}|')
lines += ['','Raw numerical records are in runs/*.log. The strong control is a mechanical difficulty check. No external frontier agent trial has been performed.','']
(a/'A-REPORT.md').write_text('\n'.join(lines))
spec=json.loads((a/'seed_spec.json').read_text())
result=dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['finite-strain anisotropic myocardial elasticity','viscous Green strain rate','two delayed fiber tension histories','identification from corrupted biaxial stress and transfer under new deformation'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
(a/'A-STATUS.json').write_text(json.dumps(result,indent=2)+'\n')
