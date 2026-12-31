from pathlib import Path
import json, ast, sys

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
spec=json.loads((a/'seed_spec.json').read_text())
e=a/'evidence'
final=e/'release'
names=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
labels=['Waveform','Pulse slope','Amplitude','Rate','Rate change']
controls={}
def load(name):
    path=final/(name+'.log')
    if not path.exists(): path=e/(name+'.log')
    lines=path.read_text().splitlines()
    d=json.loads(lines[0])
    if len(lines)==3: assert float(lines[1])==d['reward']
    d['peak']=int(lines[-1])/2**30
    return d
def as_array(name):
    line=next(s for s in (t/'tests/grade.py').read_text().splitlines() if s.startswith(name+' ='))
    return ast.literal_eval(line.split('array(')[1][:-1])
limits=as_array('LIMIT')
caps=as_array('CAP')
def fails(row,lim):
    return [k for k,x,y in zip(labels,row,lim) if x>y]
def check(d,ok):
    assert d['reward']==int(ok)
    assert len(d['scores'])==12
    assert [max(row[j] for row in d['scores']) for j in range(5)]==d['worst']
    assert all(abs(sum(row[j] for row in d['scores'])/12-d['pooled'][j])<1.e-12 for j in range(5))
    assert (not fails(d['pooled'],limits) and not fails(d['worst'],caps))==ok
    assert d['peak']<3
def show(v):
    return ' | '.join(f'{x:.6f}' for x in v)

runs=[]
for suite in ['dev','fresh']:
    pair=[load(suite+str(i)) for i in [1,2]]
    assert pair[0]['scores']==pair[1]['scores']
    for d in pair:
        check(d,True)
        assert d['seconds']<120
    runs+=pair
dev,_,fresh,_=runs
assert dev['seed']!=fresh['seed']
for name in names:
    controls[name]=load(name)
    check(controls[name],False)
strong=controls[names[-1]]
killed=sum(len(fails(r,caps))>=2 for r in strong['scores'])
assert killed>=4 and len(fails(strong['pooled'],limits))>=2
r=['''# Role A verification

## Scope and integration

The target is waveform-level rPPG recovery under changing interference. This is an extension at the input and output of the complete independently specified Algorithm 1. No foundation model, face data, GPU, network, weight file or training is required. The seed's GPU flag described the full model. This task measures the signal subsystem only. It makes no claims of clinical validation, language performance or replication of the paper's dataset scores. See PROVENANCE.md for source lineage and implementation differences.

Eight synchronized regional traces share a latent, nonstationary pulsatile blood volume signal with changing reflected harmonics and breathing-related modulation. Pan, tilt and light have separate noisy instruments, unknown color and delay couplings, periodic interference and broadband components. Gain drift, local baseline variation, independent noise and tracking failures interact. Each of 12 conditions contains 40 independent 40 s records at 30 Hz. This gives 576,000 frame targets and 33,120 local rate targets per suite. Conditions vary several factors together.

The grade process hashes both fixed source prefixes, loads the checked PulseSeries implementation and invokes the recovery and readout extensions in separate processes. Only the submitted waveform passes through the frozen CPU transform into the readout. The solution also uses the upstream sparse detrending operator. Results must be finite native float64 arrays, length 1200 and 69, with absolute mean and population scale error at most 1e-6 on the waveform, peak at most 6, rate in [40,180] and adjacent steps at most 24. All four reference runs passed all hard checks. The worker protocol isolates normal inputs. It is not a security sandbox for hostile root code.

Independent operator checks in check_operator.py cover flat, constant, boundary impulse and random rows. Reversing batch order gave exact agreement and independent scalar filtering agreed to 2.67e-15 maximum absolute error. Both starter and solved smoke tests passed. The contract pins the time origin, endpoint convention, inclusive latent rate indices, half-open envelope windows, standardization, transfer function edges, no lag search and exact comparisons. There is no implicit spectral peak or tie convention.

## Reference

The reconstruction alternates robust global and local motion fits, patch reliability estimation and gain alignment with a regularized cardiac phase and envelope fit. A harmonic spectral path initializes phase. Banded curvature penalties, partially pooled reflected-wave coefficients and iterative phase updates separate changing morphology from short corruption. The second stage detrends the transformed waveform, tracks a harmonic ridge, demodulates phase and fits local harmonics at shared rate boundaries. This couples motion cancellation, shape preservation and rate dynamics. A narrow filter loses reflected energy and respiratory modulation. A broad passband retains artifacts that corrupt derivatives and local phase.

## Oracle results

Headroom is 100 × (ceiling − loss) / ceiling. Worst denotes the maximum of the 12 condition means separately for each axis. All figures below are rounded for display only. During calibration, a rate cap had excess slack and a later draw exposed too little slope margin. Condition limits were balanced across those draws before the final independent seed was run. The oracle was unchanged. A third calibration draw passed with 24.76% margin on the worst rate check at 1.44 bpm. The final comparison tightens that one cap to 1.42 bpm. Both runs of each suite and all controls are rescored from their full precision matrices with the final limits. The dev and fresh pairs below run directly under the released limits. The final fresh seed was drawn after the thresholds were frozen.

| Level | Axis | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''']
for key,lim in [('pooled',limits),('worst',caps)]:
    for label,x,y,z in zip(labels,dev[key],fresh[key],lim):
        margins=[100*(1-v/z) for v in (x,y)]
        print(key,label,margins)
        assert min(margins)>=15 and max(margins)<=24
        r.append(f'| {key} | {label} | {z} | {x:.6f} | {margins[0]:.2f}% | {y:.6f} | {margins[1]:.2f}% |')
r.append('''
Run pairs have exactly identical unrounded condition matrices. The internal timer covers generation, both workers and transform through scoring. Peak is cgroup memory.peak for the entire container. GPU allocation is zero.

| Run | Seed | Seconds | 600 s / measured | Peak GiB | Reward |
|---|---:|---:|---:|---:|---:|''')
for name,d in zip(['dev1','dev2','fresh1','fresh2'],runs):
    r.append(f"| {name} | {d['seed']} | {d['seconds']:.2f} | {600/d['seconds']:.2f}× | {d['peak']:.3f} | 1.0 |")
r.append('''
## Mechanical negative controls

The untouched starter uses a mean and local periodogram. The bypass writes a separate motion-regression estimator and spectral readout, leaving the actual entry points untouched. The static control installs global reference regression, median spatial pooling, bandpass filtering and a single full-record rate. The strong control fits overlapping Huber-weighted lagged motion regressions with ridge regularization, robust variance-weighted spatial fusion, harmonic Viterbi masks and overlap-add reconstruction. It then tracks a second spectral path and refines local phase with an analytic signal. All four returned well-formed outputs. Their failures were measured on the dev data.

| Control | Waveform | Slope | Amplitude | Rate | Rate change | Pooled misses | Conditions missing ≥2 caps | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for name,d in controls.items():
    r.append(f"| {name} | {show(d['pooled'])} | {len(fails(d['pooled'],limits))} | {sum(len(fails(s,caps))>=2 for s in d['scores'])} | 0.0 |")
r.append('''
### Strong control by condition

| Condition | Waveform | Slope | Amplitude | Rate | Rate change | Failed axes |
|---|---:|---:|---:|---:|---:|---|''')
for label,row in zip(['lamp','turn','exercise','dim','crossing','colored','slow','cover','speech','recovery','reflection','cadence'],strong['scores']):
    r.append(f"| {label} | {show(row)} | {', '.join(fails(row,caps)) or 'none'} |")
r.append('''
## Additional calibration checks

The following independent draws informed cap selection. All three pairs passed twice. Their underlying condition means were also rechecked at the final thresholds. The fresh suite above was reserved until after this calibration.

| Seed | Level | Waveform | Slope | Amplitude | Rate | Rate change |
|---|---|---:|---:|---:|---:|---:|''')
for prefix in ['unseen','calibration/fresh','locked/fresh']:
    d1,d2=[load(prefix+str(i)) for i in [1,2]]
    assert d1['scores']==d2['scores']
    check(d1,True)
    check(d2,True)
    for key,lim in [('pooled',limits),('worst',caps)]:
        assert all(.15 <= (1-v/z) <= .24 for v,z in zip(d1[key],lim))
        r.append(f"| {d1['seed']} | {key} | {show(d1[key])} |")
r.append(f'''
## Reproduction

Harbor 0.28.0 loaded the task with its local Task parser. Verification used the requested ARM64 Docker image directly. From the benchmark root, build the task environment as `bmebench-a-{a.name}:dev`. Run `authoring/{a.name}/bench.sh oracle` for the shipped test script, or append `{fresh['seed']} 40` for the independent grade entry point. Replace oracle with any control directory name for the installed controls. The script uses two CPUs, two threads per specified library, disabled networking, a 3 GiB memory and swap limit, read-only verifier and solution mounts and automatic removal. Evidence is in evidence/release and evidence. This is a mechanical comparison, with no live frontier-agent trial.
''')
(a/'A-REPORT.md').write_text('\n'.join(r))
status={k:spec[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=spec['head_sha'],real_system_mechanisms=['regional rPPG reconstruction with changing motion and illumination','three-level time and wavelet domain stabilization','local cardiac phase and heart-rate tracking'],wrong_controls_failed=4,strong_baseline_failed_regimes=killed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
