from pathlib import Path
from hashlib import sha256
import json
import ast

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
grade=(t/'tests/grade.py').read_text()

def extract(name):
    return ast.literal_eval(grade.split(name+' = np.array(')[1].split(')')[0])
pool=extract('LIMITS')
caps=extract('CAPS')
names=['V (mV)','Q (ms)','T (ms)','X (mm)','U (mm/s)','A (ratio)']
short='V Q T X U A'.split()
def flags(vals,lim):
    return [n for n,x,l in zip(short,vals,lim) if x>l]

def read(name):
    lines=(a/'results'/name).read_text().splitlines()
    def find(key):
        return [list(map(float,l.split()[1:])) for l in lines if l.startswith(key+' ')]
    m=find('regime')
    out=dict(reward=lines[-2], peak=int(lines[-1])/2**30)
    if not m:
        assert 'NotImplementedError' in lines
        return out
    assert len(m)==12
    rows=[l[1:] for l in m]
    axes=[flags(v,caps) for v in rows]
    sig='\n'.join(l for l in lines if l.startswith(('regime ', 'pooled ', 'safety ')))
    out.update(digest=sha256(sig.encode()).hexdigest(), rows=rows,
               avg=find('pooled')[0],worst=[max(c) for c in zip(*rows)],
               phys=find('safety')[0], time=find('seconds')[0][0],
               one=sum(bool(x) for x in axes), two=sum(len(x)>=2 for x in axes), axes=axes)
    return out

def metrics(v):
    return ' | '.join(f'{x:.8g}' for x in v)
def head(x,limit):
    return f'{100*(1-x/limit):.2f}%'

runs=['dev1','dev2','fresh1','fresh2','confirm1','confirm2']
controls=['nop','standalone_bypass','decoupled_or_static','no_tags','joint_huber','strong_competent_baseline']
r={k:read(k) for k in runs+controls}
for i in [0,2,4]:
    assert r[runs[i]]['digest']==r[runs[i+1]]['digest']
assert all(r[k]['reward']=='1.0' and r[k]['time']<120 for k in runs)
assert all(r[k]['peak']<3.0 for k in r)
assert all(r[k]['reward']=='0.0' for k in controls)
strong=r[controls[-1]]
assert strong['two']>=4 and len(flags(strong['avg'],pool))>=2
out=[]
def line(s=''):
    out.append(s)
line('''# Round 0 engineering report

## Scope and execution

This is an offline inverse problem for a synthetic ventricular calibration rig. It targets the multiscale ECG conditioning mechanism isolated by the manuscript's encoder ablations. The real source and the differences from the trained generator are documented in PROVENANCE.md. CPU suffices. The image uses the authorized ARM64 physics and robotics base with no installation, CUDA reservation or compose override.

The two independently loaded submission interfaces communicate via physical lead estimates and uncertainty arrays. The verifier reconstructs a complete trajectory in a separate process using the fixed calibration. It checks the immutable prefix and the geometry module by digest. Both clean and recovered voltages enter the extracted reference-relative delay operator and dyadic phase embedding. Their outputs affect shortening, timing, torsion, the projected measurements, and the geometry score. The syntax trees of both original methods and their vendored counterparts match after removal of docstrings (prove.py). In an independent 48-beat ablation with the true state fixed, zeroing the phase features changed ideal tag readings by 0.7062 mm RMS and produced 0.6831 mm position, 5.2567 mm/s velocity and 0.02305 relative area error (coupling.py, results/coupling). A separate standalone estimator generated a valid array in its own test but could not supply either required workspace interface.

The oracle jointly fits fractional shifts, log gains and baseline coefficients in colored voltage noise. It propagates local uncertainty into a temporally correlated spatial model. Its block solve includes the full cross-field prior, a local deformation Jacobian and track offsets eliminated per track. It re-evaluates the actual electrical conditioning during refinement. It scores suspected contact faults using all four measurements together after subtracting that contact's contribution to the current information matrix. Prediction uses no hidden labels, case identity or seed.

Each suite covers 12 regimes, four independent 48-beat series per regime, 2,304 beats, 16,588,800 voltage samples before missingness, 147,456 projected displacements, and 22,118,400 vertex positions. Regimes combine different signal color, timing, disruptions of interbeat continuity, lead outages, electrode faults, shape, projection bias and tracking noise. R1 is colored interference, R2 loss of II, R3 anterior dropout, R4 augmented limb loss, R5 rapid decorrelation with high fault burden, R6 limb dropout with tracking scatter, R7 strongly correlated noise and two absent chest channels, R8 high track bias, R9 reference plus lateral loss, R10 a large chamber with limb loss, R11 low-color noise with V2 absent, and R12 early repolarization with frequent faults. These are controlled perturbations, with no clinical claims.

## Reproducibility

The final verifier used the development seed 38916527. A separate pilot seed 70682476 was used for calibration. With the oracle frozen, a first independent suite used seed '''+(a/'fresh_seed').read_text().strip()+'''. Its 24.63% worst-voltage headroom led to tightening that single regime cap from 0.00795 to 0.0078 mV. No solver or data changes followed. Both suites were rerun and a further untouched confirmation suite was drawn after this change with seed '''+(a/'confirm_seed').read_text().strip()+'''. Each run used a clean docker run --rm container from bmebench-a-bme-182-neurips-from-heartbeat-to-cardioch:dev, two CPUs, 3 GiB including swap, disabled networking and no GPU. The private verify wrapper copies the tests and changes only the seed for independent evaluation. Times cover the scoring program, imports inside main, child startup and scoring. Memory is cgroup memory.peak. Repeat hashes cover all regime, pooled and safety values in printed order. The timeout factor uses the 600 second Harbor limit.

| Run | Reward | Seconds | Timeout factor | Peak GiB | Result SHA-256 |
|---|---:|---:|---:|---:|---|''')
for k in runs:
    d=r[k]
    line(f"| {k} | {d['reward']} | {d['time']:.3f} | {600/d['time']:.2f}× | {d['peak']:.3f} | {d['digest']} |")
line('''
## Calibration

Headroom is 100 times (ceiling minus measured error) divided by ceiling. Regime rows use the worst regime independently for each axis. All scores are errors, lower is better.

| Lock | Metric | Ceiling | Dev | Headroom | First independent | Headroom | Confirmation | Headroom |
|---|---|---:|---:|---:|---:|---:|---:|---:|''')
for key,lim in [('avg',pool),('worst',caps)]:
    for i,n in enumerate(names):
        x,y,z=[r[k][key][i] for k in ('dev1','fresh1','confirm1')]
        line(f'| {key} | {n} | {lim[i]} | {x:.8g} | {head(x,lim[i])} | {y:.8g} | {head(y,lim[i])} | {z:.8g} | {head(z,lim[i])} |')
line('''
| Hard check | Bound | Dev | First independent | Confirmation |
|---|---:|---:|---:|---:|
| Two stage array contracts and intact calibration | all | pass | pass | pass |
| Finite values, positive scales and coefficient magnitudes ≤ 6 | zero violations | 0 | 0 | 0 |''')
for i,(n,l) in enumerate(zip(['Smallest oriented dot product (mm⁴)','Largest step (mm)','Largest excursion (mm)'],[0,3.5,24])):
    def val(k):
        x=r[k]['phys'][i]
        return f'{x:.8g} ({head(x,l)})' if l else f'{x:.8g}'
    line(f"| {n} | {l if l else '> 0'} | {val('dev1')} | {val('fresh1')} | {val('confirm1')} |")
line('''
## Regime-level oracle evidence

Numbers are arithmetic means of per-beat RMS errors in the units above.

| Suite | Regime | V | Q | T | X | U | A |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for k in ('dev1','fresh1','confirm1'):
    for i,row in enumerate(r[k]['rows']):
        line(f"| {k} | {i+1} | {metrics(row)} |")
line('''
## Wrong controls

The untouched and standalone cases failed at the required acquisition entry. The static case uses the full waveform fit and robust spatial estimation with a reserve proxy. The no-tags ablation retains the oracle electrical and temporal inference. The two joint controls use the oracle front end, covariance prior and block solver, nonlinear re-evaluation, offset elimination and 16 iterations. The first uses Huber weights. The stronger one uses redescending Cauchy weights with a diminishing scale floor for the electrical observations and robust Huber track fitting. It uses every sensor and returns physically admissible trajectories.

| Control | Reward | Pooled misses | Regimes with misses | Regimes with ≥2 misses | V | Q | T | X | U | A |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for k in controls:
    d=r[k]
    tail='interface | — | — | '+' | '.join(['—']*6)
    if 'avg' in d:
        tail=f"{', '.join(flags(d['avg'],pool))} | {d['one']} | {d['two']} | {metrics(d['avg'])}"
    line(f"| {k} | {d['reward']} | {tail} |")
line('''
### Strong baseline by regime

| Regime | V | Q | T | X | U | A | Missed caps |
|---|---:|---:|---:|---:|---:|---:|---|''')
for i,(v,f) in enumerate(zip(strong['rows'],strong['axes'])):
    line(f"| {i+1} | {metrics(v)} | {', '.join(f) or 'none'} |")
line('''
Full numerical logs are in results/. The supplementary no_tags run invoked the shipped test script directly. The script check.py independently checks the public manifest, executable syntax, CPU metadata and the twelve numeric limits against the published table. The controls establish mechanical discrimination only. No blind frontier-model trial has been performed. The authored task and smoke test contain no published paper identifiers or hidden cases. See PUBLIC-HANDOFF.md for the public inventory.''')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')

for k in runs:
    for v,limit in zip(r[k]['avg']+r[k]['worst'],pool+caps):
        assert .15 <= 1-v/limit <= .24
(a/'A-STATUS.json').write_text(json.dumps(dict(
    status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],
    stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
    real_system_mechanisms=['Multiscale reference-relative ECG delay and lag phase embedding',
                            'Joint voltage and sparse projected displacement inversion',
                            'Beat-resolved torsion, shortening and surface kinematics'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong['two']),indent=2)+'\n')
