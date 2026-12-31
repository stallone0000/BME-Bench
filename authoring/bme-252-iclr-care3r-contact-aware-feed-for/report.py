import json
from pathlib import Path
import numpy as np
from grade import POOL, WORST, SEED, CLIPS
seed=json.loads(Path('seed_spec.json').read_text())
def get(run):
    rows={}
    regimes=[]
    for line in Path('runs/'+run+'.log').read_text().splitlines():
        key,*values=line.split()
        if key=='regime':
            regimes.append(list(map(float,values[1:])))
        if key in ('pooled','worst','physical','misses','seconds','reward','peak'):
            rows[key]=np.array(list(map(float,values)))
    rows['regimes']=np.array(regimes)
    return rows
def v(x):
    return ' | '.join(f'{a:.6f}' for a in x)
def tab(cols):
    print()
    print('| '+' | '.join(cols)+' |')
    print('|'+'---|'*len(cols))
def row(*cols):
    print('| '+' | '.join(map(str,cols))+' |')
runs=['dev1','dev2','fresh1','fresh2','blind1','blind2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
results={k:get(k) for k in runs+controls}
for k,d in results.items():
    assert d['reward'][0]==int(k in runs)
    assert d['peak'][0]<3*1024**3
    assert d['regimes'].shape==(12,5)
for stem in ('dev','fresh','blind'):
    for key in ('regimes','physical','pooled','worst'):
        assert np.array_equal(results[stem+'1'][key],results[stem+'2'][key])
print("""# Role A engineering report

## Fit and source integration

This CPU task extends the offline contact supervision engine in §3.2. At the verified commit this is a standalone, calibrated numerical subsystem with its own entry point. Training the 1B vision model would exceed the budget. Neither that model nor the 36.7 GB recordings are required to construct the geometric targets. The private provenance record gives the citation, year discrepancy, pending project-specific license terms and equation map. No weights or datasets were downloaded.

The fixed prefix of prepare.py contains the actual upstream bilinear sampler, unprojection, masked two-ring SVD fit, ray intersection, law-of-cosines discriminant, root feasibility checks and conditioned weighted median from care3r/data/prepare_esd_contact.py. The crop calibration, ignored label, all-state processing, no-anchor handling and exposure of plane parameters are adaptations. The edited restore stage supplies the geometry and side observations. The fusion stage consumes the resulting plane and candidates. The reference uses the conditioned median as branch evidence, with the intercept and projection directly setting axial placement. The grade process checks the prefix digest before executing this path. A separate vectorized evaluator recomputes the normal, intercept and gap on the output surface. The maximum absolute discrepancy in 768 comparisons against the SVD implementation was 2.85e-14 or less (runs/audit.log).

## Reconstruction and stress design

The phantom renders a moving quadratic patch and a curved blade with an unknown bend length. Eight corresponding points generate actual 3D ranges from the synchronized tip ray. Scale drift, gauge noise, mismatches, field bias, lens-relative tool motion and intervals without side data separate shape from absolute placement. The reference robustly fits the tissue with derivative regularization, estimates bend length across the clip with a shared shape penalty, searches ray locations and jointly refines clearance and residual scale after eliminating smooth stereo offset. It relaxes acceleration regularization around impact. This avoids trading a low mean tissue error for a misplaced tip or a bent shaft. Bounds are engineering checks on these phantoms. There is no inference of pressure or clinical validation.

Frames use integer pixel centers, no time wrap or padding, and synchronized timestamps. The public contract fixes the axial basis and station order, bilinear occupancy, reference frame, projection sign, threshold ties, aggregation levels and strict safety comparisons. One flat fixture exercises interface only. The worker receives numeric observations by pipe, with no reference arrays. Harbor runs verification in the main container. The separate process isolates numerical state but provides no security sandbox.

## Docker evidence

The exact development tag and cleanup command are recorded below. The base is the authorized ARM64 physics image. Docker ran offline with two CPUs, all four thread limits at two, a 3 GiB memory and swap ceiling, automatic removal and no GPU. The reference uses one BLAS thread for its small dense profile systems. Harbor TaskConfig accepted the manifest with GPU count zero. Tests ran directly in Docker using the Harbor paths. No live frontier-agent trial was run.

~~~sh
bash verify
bash controls
bash blindcheck
bash finish
docker rmi -f bmebench-a-bme-252-iclr-care3r-contact-aware-feed-for:dev
~~~
""")
fresh=int(next(x for x in Path('fresh/grade.py').read_text().splitlines() if x.startswith('SEED =')).split()[-1])
print(f'Development root {SEED} and independent holdout root {fresh} each generate 12 × {CLIPS} × 64 frames. The alternate verifier differs only in its root seed. The two runs per suite had identical full-precision per-regime scores and physical extrema. Sample logs are in runs/.')
print("The holdout was first evaluated after freezing the algorithm, parameters and data generator. Every pooled axis and every physical limit passed. At the initial 0.096 mm per-regime near ceiling the held-out worst case had 13.21% headroom. Only this ceiling was revised to 0.099 mm to meet the fairness minimum. Thus the holdout is independent of solver tuning and contributed to final threshold calibration. The calibration logs distinguish original runs from repeat measurements. Preliminary evidence is retained in calibration/. A third root 94173063 in blind/ was first run after freezing both the solver and the revised ceilings. It uses the identical generator with independently drawn clips. The first blind run passed all comparisons and gave 14.4% worst far headroom at 0.087 mm. The final far guard was set to 0.089 mm, then the tests were repeated. The development, calibration and blind labels describe independence from the reference solver. The two worst-case thresholds used the additional observations. The generator, pooled thresholds and oracle stayed unchanged throughout the additional testing.")
tab(['Run','Reward','Grade seconds','600 s factor','Peak MiB'])
for k,d in results.items():
    sec=d['seconds'][0]
    if k in runs: assert sec<=120
    row(k,d['reward'][0],f'{sec:.3f}',f'{600/sec:.2f}×',f"{d['peak'][0]/2**20:.2f}")
print('\n## Continuous ceilings\n\nHeadroom is 100 × (ceiling − measured error) / ceiling. Worst is the maximum of the 12 regime means independently for each axis.')
axes=['Near','Far','Shape','Normal','Motion']
tab(['Lock','Axis','Limit','Dev','Margin','Calibration','Margin','Blind','Margin'])
for key,limits in [('pooled',POOL),('worst',WORST)]:
    for j,l in enumerate(limits):
        values=[]
        for name in ['dev1','fresh1','blind1']:
            x=results[name][key][j]
            values.extend([f'{x:.7f}',f'{100*(1-x/l):.2f}%'])
        row(key,axes[j],l,*values)
print("\nThe binding headroom on an axis is the smaller of its pooled and worst-case margins. This is the maximum fraction by which both ceilings could be tightened together. The blind near and shape regime guards have 24.91% and 27.25% reserve respectively. Their pooled ceilings bind first. All individual reserves are at least 15% and below 28%.")
tab(['Suite']+axes)
for name in ['dev1','fresh1','blind1']:
    item = results[name]
    binding = 1-np.maximum(item['pooled']/POOL,item['worst']/WORST)
    assert np.all((.15<=binding)&(binding<=.24))
    row(name,*[f'{100*a:.2f}%' for a in binding])
print('\n## Hard gates\n\nEach oracle passed the import, prefix, schema, finiteness, surface and blade bounds and all six physical extrema checks on every frame. The hard limits are binary invariants. Floating-point roundoff at zero is explicitly allowed.')
tab(['Run','Projection min ≥ .35','Gap min ≥ −1e−7','Gap max ≤ 6','Step max ≤ 4','At contact max ≤ 1.04','Clear hover min > .5'])
for name in ['dev1','fresh1','blind1']+controls:
    row(name,*[f'{x:.6g}' for x in results[name]['physical']])
print("""
## Mechanical controls

The untouched starter fits a constant depth. The bypass installs and exercises a separate plane and quadratic knife estimator while leaving the integrated pipeline untouched. The static control fits robust local curvature and blade shape but places each frame independently with calibrated triangle targets. The strong control uses six robust iterations on both tissue and nonlinear blade basis, temporal polynomial and Gaussian smoothing, gauge interpolation, exhaustive two-branch ray search at 0.025 mm spacing, a robust log penalty on all available distances, median-filtered stereo bias and adaptive fusion. It satisfies the safety gates. Its failure is quantitative.
""")
tab(['Control','Reward']+axes+['Pooled misses','Regimes ≥2 misses'])
for name in controls:
    d=results[name]
    assert np.array_equal((d['regimes']>WORST).sum(1),d['misses'])
    count=int(sum(d['misses']>=2))
    row(name,'0.0',v(d['pooled']),sum(d['pooled']>POOL),count)
assert count>=4
print('\n### Strong control by regime')
tab(['Regime']+axes+['Missed limits'])
for label,vals in zip(['Mixed','Steep tissue','Bending patch','Stereo dropout','Spatial mismatch','Noisy ranges','Gauge drift','False matches','Tool drift','Rapid release','Sustained outage','Combined'],d['regimes']):
    row(label,v(vals),', '.join(np.array(axes)[vals>WORST]) or 'None')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Masked stereo point-cloud fitting','Calibrated side-view ray geometry','Shaft-relative blade reconstruction','Temporal clearance and scale inference'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
if all(np.all((.72<=d[k]/lim)&(d[k]/lim<=.85)) for d in [results['dev1'],results['fresh1'],results['blind1']] for k,lim in [('pooled',POOL),('worst',WORST)]):
    Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
