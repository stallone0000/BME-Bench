from pathlib import Path
import json,re

def read(n):
    lines=Path('results/'+n+'.log').read_text().splitlines()
    return json.loads(lines[-2]),next((float(s.split()[1]) for s in lines if s.startswith('runtime ')),0),int(lines[-1])
limits=json.loads(Path('limits.json').read_text())
names=['Image','Detail','Motion','Local bias','Missed detail','Interval']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
data={}
for suite in ['dev','fresh']:
    a,b=[read(suite+str(i)) for i in [1,2]]
    assert a[0]==b[0] and a[0]['reward']==1
    values=a[0]
    worst=list(map(max,zip(*values['regimes'])))
    data[suite]=[values['pooled'],worst]
    print(suite,values['key'],a[1:],b[1:])
    for k,vals in enumerate(data[suite]):
        print([round(100*(1-v/l),2) for v,l in zip(vals,limits[k])])
for n in controls:
    o,_,_=read(n)
    assert o['reward']==0
    print(n,o.get('error',o.get('regime_failures')))
strong=read(controls[-1])[0]
count=sum(i>=2 for i in strong['regime_failures'])
assert len(strong['failed'])>=2 and count>=4
lines=[]
def put(s=''):
    lines.append(s)
put('''# Role A engineering report

## Design and scope

The tested system acquires one fully sampled reference and then 12 of 96 columns every 25 ms. Each image is a polar sector with depth samples spanning 150 mm. At 1540 m/s this is 2.338 ms of pulse travel per cine frame against a 2.4 ms allocation. This is an offline retrospective experiment. Execution times below measure the entire suite and make no claim of live scanner throughput.

The private generator constructs apical myocardial and chamber boundaries, papillary and valve echoes and spatially correlated quadrature speckle with log compression. It varies geometry, deformation, out-of-plane decorrelation represented by correlated innovations, probe shifts and moving attenuation. Each regime stratifies four subjects by ventricular width. Each suite has 864 sparse frames. Only the calibration and the columns committed by the preceding action are released through the scanner interface.

The fixed engine uses the extracted AgentState, recover, FIFO and particle aggregation code, with NumPy replacing the tensor backend. Pixelwise pairwise Gaussian entropy from the checkout drives the action score with the line variance reduction from the upstream selector. The fixed mask FIFO sets what can be observed on the next step. Measured zeros are protected by an explicit mask. The private gate checks the three engine hashes, exercises the actual callbacks and verifies both output and particle projection. A separate reconstruction script has no path into this loop.

The oracle fits displacement and gain fields to the available columns of each frame. A robust iterated solve updates a damped velocity prediction with smoothness varying by spatial frequency. The two displacement fields and gain have different bandwidths and prediction dynamics. Residual interpolation, antithetic perturbations and projection give four image histories. A constrained batch optimizer trades predicted structural coverage against posterior disagreement and spacing. The full calibration and deformable image prior replace the external trained diffusion network. See PROVENANCE.md for precise scope and source attribution.

An instrumented 18-frame cine (cross_check.py and cross_check.log) confirmed 18 calls each to recover, posterior sampling, pairwise particle comparison, pixel entropy, line variance, selection, belief aggregation and hard projection. The buffer shifted 19 times including calibration. Recomputing all six losses on this cine using separate reductions, explicit endpoint differences, a padded 2D convolution and direct vector norms agreed within 4e-17.

## Calibration history

An early calibration run showed drift in the unobserved brightness modes under moving shadow. Damping gain prediction separately reduced local bias on that regime from 0.01887 to 0.01508 before the final action revision. An exploratory held-out suite then gave 26.7% slack on the worst acquisition axis. The old weighting squared each line's already squared gradient norm. The final score is the relative angular gradient norm outside the covered region. This reduces sensitivity to individual bright interfaces. The oracle and strong control were both adjusted to use the same revised weights. The final development and held-out replays below use the revised metric, a newly built image and a new held-out seed. Prior logs are under exploratory/.

## Reproduction

Build environment/ with the authorized tag, then run batch.sh here. run.sh binds only the private harness and the solution, uses the given two-core Docker flags, disables networking and caps memory at 3 GiB. The evaluator additionally limits BLAS to one thread for these small solves. The fresh seed was drawn after fixing the solution and limits and recorded in fresh.key. It resamples every subject and noise stream independently under the same 12 profiles. These are internal mechanical checks for Role B, with no Harbor run or frontier-agent claim.

## Oracle runs

| Suite | Seed | Runs in seconds | Peak cgroup MiB | Reward | SHA-256 of actions, images and beliefs |
|---|---:|---:|---:|---|---|''')
times=[]
for name in data:
    a,b=[read(name+str(i)) for i in [1,2]]
    times.extend([a[1],b[1]])
    put(f"| {name} | {a[0]['key']} | {a[1]}, {b[1]} | {max(a[2],b[2])/2**20:.2f} | 1.0 twice | {a[0]['trace']} |")
put(f"""
All outputs and raw losses matched exactly across the two clean containers for each suite. The 600 s verifier timeout gives {600/max(times):.1f}× the longest measured evaluator time. CPU only, zero VRAM. Times include phantom generation and scoring as logged in results/.

## Dual limits

Headroom is 100 × (limit − measured) / limit. Worst means the maximum four-subject score across all regimes, computed separately for each loss. No rounded values enter grading.

| Scope | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for k,label in enumerate(['Pooled','Worst']):
    for i,axis in enumerate(names):
        lim=limits[k][i]
        dev,fresh=[v[k][i] for v in data.values()]
        put(f'| {label} | {axis} | {lim} | {dev:.8f} | {(1-dev/lim)*100:.2f}% | {fresh:.8f} | {(1-fresh/lim)*100:.2f}% |')
put('''
Discrete checks have no slack. Each oracle run satisfied all 864 calls, including the unused final proposals. Each batch had 12 valid distinct indices, no uncovered distance above seven, exact FIFO history, finite in-range float64 particles of shape (4,96,96,3), and zero mismatches on observed samples before and after projection.

## Controls on the development suite

| Control | Reward | Pooled failures | Regimes failing ≥2 axes |
|---|---:|---|---:|''')
for n in controls:
    o,_,_=read(n)
    failure=o.get('error') or ', '.join(names[i] for i in o['failed'])
    nreg=sum(i>=2 for i in o['regime_failures']) if 'regime_failures' in o else 'N/A'
    put(f"| {n} | {o['reward']} | {failure} | {nreg} |")
put('''
The untouched scanner and the standalone shape-preserving interpolator never supply the required perception method. The decoupled control uses rolling equispaced beams with temporal and spatial cubic residual recovery. The strong control tracks motion and gain using a fourth-degree two-dimensional polynomial basis, robust reweighting, three axial scales, a velocity predictor, tapered residual splines and adaptive particle spread. It gets the same batch optimizer as the oracle. Its failures arise with valid images and actions.

| Control | Image | Detail | Motion | Local bias | Missed detail | Interval |
|---|---:|---:|---:|---:|---:|---:|''')
for n in controls[2:]:
    put('| '+n+' | '+' | '.join(f'{v:.8f}' for v in read(n)[0]['pooled'])+' |')
put('''
| Regime | Strong control axes exceeding regime limits |
|---|---|''')
for label,row in zip(['Mixed contraction','Probe drift','Hyperdynamic shortening','Decorrelating scatter','Moving shadow','Phase acceleration','Leaflet excursion','Regional strain','Lateral step','Twist','Axial recoil','Oscillatory probe'],strong['regimes']):
    put('| '+label+' | '+', '.join(n for n,v,l in zip(names,row,limits[1]) if v>l)+' |')
put('''
The full per-regime values, resource logs and exact trace hashes are retained under results/. The earlier exploratory calibration logs are separate from these final receipts. Only the interface smoke is in the workspace. The private gate is for known controls and reference implementations. It runs in-process and should not be treated as an isolation boundary for arbitrary submissions.''')
Path('A-REPORT.md').write_text('\n'.join(lines)+'\n')
