import json,re,ast
from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[1]/'tasks'/here.name
seed=json.loads((here/'seed_spec.json').read_text())
source=(t/'tests/verify.py').read_text()
limits=[ast.literal_eval(re.search(k+r' = np.array\((.+?)\)',source)[1]) for k in ('LIMIT','WORST')]
def read(name):
    text=(here/'evidence'/(name+'.log')).read_text()
    results=dict(name=name,reward=float(re.search(r'reward=([.0-9]+)',text)[1]),
        time=float(re.search(r'real\s+0m([.0-9]+)s',text)[1]),
        memory=int(re.search(r'^([0-9]{6,})$',text,re.M)[1])/2**20)
    if 'pooled' in text:
        def vector(s):return list(map(float,s.split()))
        match=re.search(r'pooled \[(.*?)\] worst \[(.*?)\] safe (\w+)',text)
        results.update(values=[vector(match[1]),vector(match[2])],safety=match[3],
                       digest=re.search('code digest (.*)',text)[1])
        rows=re.findall(r'^\d+ \[(.*?)\] J (\S+) (\S+)',text,re.M)
        assert len(rows)==12
        results.update(rows=[vector(row[0]) for row in rows],
            lo=min(float(row[1]) for row in rows),hi=max(float(row[2]) for row in rows))
    return results

def fmt(vals):return ' | '.join(f'{v:.6f}' for v in vals)
runs=[read(k+str(i)) for k in ['dev','fresh'] for i in [1,2]]
wrong=[read(k) for k in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']]
assert all(r['reward']==1 and r['time']<120 and r['memory']<3072 for r in runs)
assert all(r['reward']==0 for r in wrong)
for first,second in zip(runs[::2],runs[1::2]):
    assert first['digest']==second['digest'] and first['rows']==second['rows']
lines=[]
add=lines.append
add("""# Round 0 engineering report

## System and scope

The offline CPU task estimates left ventricular material motion from two positive-frequency tag images per frame and 48 unreliable absolute tracks per target. Each scan contains ED plus six nonuniformly timed targets. The material map combines area-changing annular contraction, depth-dependent torsion, anisotropic stretch, rotated nonlinear shears and translation. Inverse mapping at pixel centers transports a perturbed tag phase. Complex noise, correlated drift, interfering stationary signal, partial dropout, fading, gross correspondence errors and random missingness complicate registration. The simulator generates new scans from hierarchical seeds. No patient data or pretrained weights are used.

Twelve profiles in index order emphasize moderate contraction, deep contraction, rotation, translation with short pitch, regional shear, late fading, sector dropout, low SNR, observer error, weak contraction with through-plane area change, combined short-pitch twist and combined decay with shear. Each has eight independent scans. The development seed is 61409 and the fresh seed is 504316. The fresh suite redraws all random parameters within the same profile families. It tests seed generalization within a simulation. Clinical generalization is outside this experiment.

## Execution and coupling

The editable module implements the missing sequence encoder in a subclass of the adapted upstream motion engine. The worker invokes inherited ED pairing. The grader accepts only signed latent codes, checks source integrity and uses a separate process to execute the fixed upstream sine layers, ReLU modulation and final linear displacement readout. The autograd operator differentiates through the annular chart, and the source projection and chord routines produce all strain scores. The Jacobian at 600 sites per frame, oriented triangles and image bounds constrain the field. The sealed reference positions and derivatives come from the analytic phantom and centered numerical differentiation. See PROVENANCE.md for the source crosswalk.

The reference uses robust spatial fits to disambiguate phase wraps, demodulated complex interpolation, iteratively reweighted updates transported by the current deformation gradient, curvature penalties, a coupled linearization of determinant variation and temporal subspace filtering. Spatial smoothing trades local motion against strain stability. Area coherence trades wall thickening against point fidelity. Temporal filtering trades noise against regional delay. The estimator needs no training, simulator parameters, fixture labels or case indices.

Checks in validate.py on additional random codes and a separate phantom draw per profile gave the following result.

"""+(here/'evidence/audit.log').read_text().strip())
add("""
## Calibration

An initial cut on seed 802176 passed with a pooled global error of 0.395129 pp but had 12.78% headroom. Before drawing the final independent suite, the pooled global cap changed from 0.453 to 0.469 pp and the per-regime cap from 0.595 to 0.610 pp. Pooled radial moved from 2.025 to 2.05 pp and worst velocity from 1.45 to 1.47 mm/s for seed variation. A second calibration pair on 337915 exposed variability in the per-regime maximum. The global worst cap moved to 0.640 pp and position tightened from 0.201 to 0.199 mm. All other limits and the solver stayed fixed. Both preliminary pairs are retained in calibration/. The final independent seed was chosen after these changes. All controls and both suites below were run with the final caps.

## Reference evidence

Run `./build`, `./check` and `./controls` in this directory to reproduce the image and evidence logs. The private run wrapper stages a temporary verifier copy with only the scan seed and count configurable. The development values are the shipped defaults. All runs use ARM64 Docker, no network, no GPU, two CPUs, a 3 GiB cgroup ceiling, no extra swap and two-thread environment variables. Numerical kernels use one thread per process. Times include the full test script. Peak memory comes from cgroup memory.peak, including both processes. Both consecutive pairs had identical code SHA-256 and all regime scores.

| Run | Reward | Seconds | 600 s / time | Peak MiB | Minimum J | Maximum J |
|---|---:|---:|---:|---:|---:|---:|""")
for r in runs:
    add(f"| {r['name']} | {r['reward']} | {r['time']} | {600/r['time']:.1f}× | {r['memory']:.1f} | {r['lo']:.5f} | {r['hi']:.5f} |")
for r in runs[::2]:
    add(f"\n{r['name'][:-1]} codes `{r['digest']}`")
add("""
Margin is 100 × (cap − error) / cap. Worst takes the maximum of each column over all 12 regime RMS values. Strain units are percentage points.

| Lock | Error | Cap | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|""")
metrics=['Position mm','Global strain','Local radial','Local circumferential','Velocity mm/s']
for lock,title in enumerate(['Pooled','Worst']):
    for j,name in enumerate(metrics):
        cap=limits[lock][j]
        row=f'| {title} | {name} | {cap} |'
        for r in runs[::2]:
            x=r['values'][lock][j]
            margin=100*(1-x/cap)
            assert 15 <= margin <= 24, (name,margin)
            row+=f' {x:.6f} | {margin:.2f}% |'
        add(row)
add("""
All four runs met the discrete gates with zero invalid codes, inverted triangles, off-image landmarks or determinant violations (allowed range 0.65–1.40). Each run checks 345,600 determinants and 165,888 triangles. Thresholds here are engineering tests on phantoms.

## Negative controls

| Control | Reward | Position | Global | Radial | Circumferential | Velocity | Physical pass |
|---|---:|---:|---:|---:|---:|---:|---|""")
for r in wrong:
    scores=fmt(r['values'][0]) if 'values' in r else '— | — | — | — | —'
    add(f"| {r['name']} | {r['reward']} | {scores} | {r.get('safety','not reached')} |")
add("""
The untouched starter and the standalone radial basis interpolation predictor leave the required module untouched. The integrity gate rejects both before scoring. The static control fits robust regularized codes to landmarks alone. The strong control performs robust track initialization, complex carrier removal, nine coarse-to-fine phase refinement steps with joint amplitude and residual weights, deformation-gradient transport, bending regularization and temporal singular value shrinkage. It passes the physical constraints and uses the same network. It lacks the reference's coupled area penalty and frequency-specific temporal filter.

| Profile | Position | Global | Radial | Circumferential | Velocity | Violated regime caps |
|---:|---:|---:|---:|---:|---:|---|""")
multi=0
for i,row in enumerate(wrong[-1]['rows']):
    failed=[name for name,x,b in zip(metrics,row,limits[1]) if x>b]
    multi+=len(failed)>=2
    add(f"| {i} | {fmt(row)} | {', '.join(failed)} |")
assert multi>=4
add(f"\nThe strong control exceeded two or more regime caps in {multi} profiles. This establishes separation against the measured controls. No frontier agent trial was performed.")
(here/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=here.name,subdomain='T06_CPS',stack='physics-robotics',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['complex myocardial tag transport and sparse tracking','frame-conditioned continuous displacement decoding','autograd deformation gradients and wall strain','transmural and cyclic chord strain'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
print('\n'.join(lines[8:20]))
if __name__=='__main__' and 'publish' in __import__('sys').argv:
    (here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
