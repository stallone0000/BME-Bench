from pathlib import Path
import re,json
base=Path(__file__).resolve().parent
e=base/'evidence'
s=json.loads((base/'seed_spec.json').read_text())
keys=['landmark','surface','overlap','volume','cycle','bending']
pool=[1.4,2.61,.125,.5,.0225,.86]
each=[1.74,3.24,.15,.596,.0277,.93]
names=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','oracle1','oracle2']
def read(name):
    txt=(e/(name+'.log')).read_text()
    def get(k):
        return re.search('^'+k+r'\s+(\S+)',txt,re.M)[1]
    rows=[list(map(float,l.split()[2:8])) for l in txt.splitlines() if l.startswith('case ')]
    mean=next((list(map(float,l.split()[1:7])) for l in txt.splitlines() if l.startswith('mean ')),[])
    wall=get('real').split('m')
    return dict(rows=rows,mean=mean,wall=60*int(wall[0])+float(wall[1][:-1]),peak=int(get('peak_bytes')),reward=get('reward'),text=txt)
logs=[read(n) for n in names]
assert [l['reward'] for l in logs]==['0.0']*4+['1.0']*2
assert all(l['text'].count('safe True')==12 for l in logs[2:])
assert logs[-1]['rows']==logs[-2]['rows']
assert logs[-1]['mean']==logs[-2]['mean']
assert all(l['peak']<3*1024**3 and l['wall']<120 for l in logs)
assert (e/'ground-truth.log').read_text().count(' truth ')==12
assert all('y0 failed' in l['text'] for l in logs[:2])
oracle=logs[-1]
strong=logs[3]
def misses(values,limits):
    return [key for key,x,y in zip(keys,values,limits) if x>y]
failed=[misses(row,each) for row in strong['rows']]
hard=sum(len(x)>=2 for x in failed)
assert hard>=4 and len(misses(strong['mean'],pool))>=2
seconds=max(l['wall'] for l in logs[-2:])
report=f"""# Round 0 engineering and gate report

Task `{base.name}` · T03_MIC · CPU on the ARM64 imaging stack

## System and evidence

The challenge study evaluates unlabeled pairwise brain MRI registration. This task reconstructs a bidirectional registration engine for known material maps without patient data or network downloads. See PROVENANCE.md for the pinned revision and source line crosswalk. One imperfect alignment can give good label transport but distort local volume or displace a small deep structure. Smoothing can hide the round-trip defect while erasing true spatial variation. All six objectives and zero folding must hold together.

The inputs are constructed in tests/phantom.py on 3D physical grids. The model includes cortical folds, a midline cleft, white matter, CSF, curved ventricular horns, paired deep structures, cerebellum and stem. Separate acquisitions share a material coordinate system, with smooth residual pose, two deformation scales and varying periventricular expansion or contraction. Each uses a receive field, signed tissue contrast differences across structures, magnitude noise and partial volume. Phase ghosts, slice blur and focal intensity change vary by regime. The registered participant receives images and spacing only. Truth maps are integrated independently with SciPy. Eight tissue classes split into 16 bilateral labels yield 512 stratified points per direction.

The public sampler retains the original misalignment. Restoring center alignment and border semantics is essential. The unchanged upstream VecInt.forward runs on both signs of the submitted physical velocity through the repaired SpatialTransformer. A separate parent process checks vector-Jacobian products, pull values and integration, then compares the fields actually produced by the worker to independent integration before scoring them. The source digital determinant and measurement routines test the full interior of both maps. A separate audit.py checks the stencils against direct signed volumes, detects a perturbed folded grid and confirms all six errors vanish on true fields across all cases. Transport Dice and round-trip error use a reference pull or composition to remove sampling bias.

The reference uses locally standardized intensities, support and signed distance channels. It brings the images toward a common midpoint via the upstream pull operator, recomputes robust image derivatives at three blur scales and solves damped linearizations with a cosine-domain high-order regularizer. This is an engineered instance optimizer, with no model training, hidden constants tied to case IDs or private data access.

## Mechanical gate

Reproduce with `bash gate.sh` from this directory. All six containers ran with Docker auto-removal, no network, two cores, a 3 GiB memory and swap cap, and no GPU. The base image supports native CPU execution, so no compose reservation was added. The image ID is `{(e/'image.txt').read_text().strip()}`. Individual raw logs are under evidence/. Wall times include test startup and all scoring. Peaks come from container memory.peak, in bytes.

| Run | Reward | Wall s | Peak bytes | Outcome |
|---|---:|---:|---:|---|
"""
reasons=['Starter passes smoke but fails the pull probe','Standalone application runs but the imported engine fails the pull probe','Centroid translation passes operators and safety, fails quantitative gates',f'Safe across 12, misses {len(misses(strong["mean"],pool))} pooled axes and ≥2 axes on {hard} cases','Passes all checks','Passes all checks']
for name,l,reason in zip(names,logs,reasons):
    report+=f"| {name} | {l['reward']} | {l['wall']:.3f} | {l['peak']} | {reason} |\n"
report+=f"""
Both clean runs have identical reported metrics to nine decimal places, 12/12 case passes, 24/24 oriented maps, zero nonpositive tested determinants, zero folded volume and all numerical probes passing. Those discrete checks allow no violations. The slower run leaves {600/seconds:.2f}× timeout headroom. The highest oracle memory peak was {max(l['peak'] for l in logs[-2:])/1024**3:.3f} GiB with zero GPU allocation. These are direct Docker tests of the Harbor task scripts. No frontier-agent trial was run.

## Binding thresholds

Headroom is 100 × (limit − error) / limit. The worst column takes the maximum over the 12 bidirectional case scores. The alternative margin relative to the oracle itself is also in the 15–24% interval on every gate.

| Error | Pool | Limit | Headroom | Worst | Limit | Headroom |
|---|---:|---:|---:|---:|---:|---:|
"""
for key,x,lim,w,wlim in zip(keys,oracle['mean'],pool,map(max,zip(*oracle['rows'])),each):
    for v,u in [(x,lim),(w,wlim)]:
        assert .15<=(u-v)/u<=.24 and .15<=(u-v)/v<=.24
    report+=f'| {key} | {x:.9f} | {lim} | {100*(1-x/lim):.2f}% | {w:.9f} | {wlim} | {100*(1-w/wlim):.2f}% |\n'
report+="""
## Control discrimination

The independent strong control is a symmetric multiresolution demons implementation. It uses locally normalized signal, a support channel, centroid initialization, 70 iterations over three resolutions with unit-aware rescaling, midpoint composition, symmetric gradients, fluid and diffusion smoothing, a determinant check and final Gaussian regularization. It satisfies all operator and orientation tests. The static control uses the fitted centroid shift only. The bypass runs a separate implementation on a shifted volume without modifying the imported engine.

| Pooled measure | Translation | Strong control | Limit |
|---|---:|---:|---:|
"""
for key,x,y,z in zip(keys,logs[2]['mean'],strong['mean'],pool):
    report+=f'| {key} | {x:.9f} | {y:.9f} | {z} |\n'
regimes=['T1 residual pose','T2 receive bias and enlargement','Inversion recovery focal change with ghost','T1 thick slices and expansion','Susceptibility contrast with ghosts','T2 noisy thick slices and contraction','T1 pronounced expansion and high motion','Inversion recovery focal change and expansion','Susceptibility contrast with bias and blur','T1 contraction and phase ghost','T2 expansion with focal change','Inversion recovery motion and focal change']
report+="""
| Case | Physical regime | Oracle | Strong control exceeds |
|---:|---|---|---|
"""
for i,(name,errors) in enumerate(zip(regimes,failed)):
    report+=f'| {i} | {name} | pass | {", ".join(errors) or "none"} |\n'
report+=f"""
The strong control exceeded one or more ceilings on {sum(bool(x) for x in failed)} regimes and at least two on {hard}. The status count uses the latter definition. The full per-case values are in the corresponding logs. These small synthetic volumes support reproducible engineering comparisons only. No clinical validity or performance on the original cohort is implied.
"""
(base/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['bidirectional 3D structural MRI registration','differentiable voxel-center resampling and stationary velocity integration','label transport, anatomical landmark error and cycle consistency','digital tetrahedral orientation and spatial morphometry'],wrong_controls_failed=4,strong_baseline_failed_regimes=hard)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
