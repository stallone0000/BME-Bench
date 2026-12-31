from review import *
names=['dev1','dev2','freshA','freshB']
controls=['nop','standalone_bypass','decoupled_or_static','robust_sparse','strong_competent_baseline']
def line(*cols): return '| '+' | '.join(str(x) for x in cols)+' |\n'
def stamp(raw,key):
    return float(re.search(r'\b'+key+r' ([.\d]+)',raw)[1])
ref=[parse(n) for n in names]
assert ref[0][0]==ref[1][0] and ref[2][0]==ref[3][0] and ref[0][0]!=ref[2][0]
assert (a/'stress/bench.py').read_text()==src.replace('571291','658013994')
report='''# Role A • cardiac pacing inverse problem

The repository at the pinned commit contains a real discontinuous cardiac solver. The base lacks its full distributed finite-element dependencies. The reduced backend keeps the compiled spatial tree visitor and the 2D nodal ionic update. The serial adaptation is described in PROVENANCE.md. This is an extension of the isolated-sheet test, with simulated optical measurements and hidden focal impulses. It does not reproduce the cluster scaling experiments.

## Execution evidence

* The original C++ visitor extracts groups from packed cell boxes. The entrant restores transfer blocks in this header. The verifier independently labels cells with the fixed build, checks reproduction of all four bilinear modes and uses the submitted blocks directly in every projected coarse system. The standalone control has the complete working Python reference estimator and leaves the header untouched.
* The scaled Q1 model has 1,024 fine and 64 coarse unknowns per sheet. Consistent mass, symmetric face terms, directional conductivity, nodal recovery and interpolated cubic current determine the seven updates. The clean path uses sparse LU. The estimated path uses a two-level V-cycle with three pre/post diagonal polynomial stages, Cholesky on the inherited operator and PCG on the batch. All 12 × 128 preparations undergo replay.
* audit.py checks the stiffness quadratic form against separately integrated cell and face terms for discontinuous random fields, the no-flux constant mode, mass row sums, symmetry and Cholesky, group sizes, camera normalization and the two native reaction identities. Both n=8 and n=16 passed. smoke.log also records the solved interface test.
* The optical inverse solver profiles frame-specific planes, performs constrained robust sparse deconvolution, initializes contact centers and fits full elliptical profiles with damped, reweighted nonlinear corrections. Its data model ignores the asymmetric shoulder. It has no fixture seeds or regime tables. The losses constrain peak recovery, spill, edge amplitude, delayed propagation and regional dose balance simultaneously.
* Hidden regimes vary directional stiffness, step size, preactivation, contact density, skew, eccentricity, optical blur, read noise, impulse noise, tilt and dropout including persistent occlusion. All inputs are generated offline. Trials within each regime have independent continuous contact locations and fresh noise. The fresh check resamples the same regime families with a different seed. It tests generalization within these families.

## Reproduction and resource audit

Harbor 0.28.0 loaded the task via Task with its default verification checks. Docker build and manual end-to-end checks used the authorized CPU base and exact development tag. run.sh mounts each solution or control and the verifier into a fresh offline container with two CPUs, the requested thread variables and a 3 GiB cgroup limit. Internal dense BLAS is limited to one thread in the reference and grader to avoid spin waits. No GPU was requested. Build the environment with the tag in run.sh and run that script with arguments dev1 dev2 freshA freshB followed by the five control names below. Only the master seed differs in stress/bench.py. Raw per-regime values are in the matching logs.

| Run | Seed | Reward | Verify s | 600 s / time | Cgroup peak MiB | Max PCG iterations |
|---|---:|---:|---:|---:|---:|---:|
'''
for i,(rows,m,raw) in enumerate(ref):
    runtime=stamp(raw,'seconds')
    peak=stamp(raw,'peak')/2**20
    assert len(rows)==12 and stamp(raw,'reward')==1 and runtime<120 and peak<=3072
    report+=line(names[i],571291 if i<2 else 658013994,1,f'{runtime:.2f}',f'{600/runtime:.1f}',f'{peak:.1f}',max(map(int,re.findall('iters (\\d+)',raw))))
report+='''
All logged regime values agree between repeats to all nine reported decimals. All four runs passed exact shape and dtype checks, finite and bounded impulses, transfer reproduction, solver convergence and finite bounded voltage at every replay step. These are hard gates with no partial credit.

## Accuracy

Headroom is 100 × (limit − measured) / limit. Each worst value is the maximum over regime means on its own axis. Displays use the nine-decimal regime logs. The grader compares unrounded values.

| Lock | Axis | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
'''
for i,kind in enumerate(['Pooled','Worst']):
    for j,axis in enumerate(['Core','Spill','Edge','Late','Charge']):
        cap=limits[i][j]
        cells=[]
        for k in (0,2):
            v=ref[k][1][i][j]
            h=gap(v,cap)
            assert 15<=h<=24,(kind,axis,h)
            cells.extend([f'{v:.8f}',f'{h:.2f}%'])
        report+=line(kind,axis,cap,*cells)
report+='''
## Mechanical controls

| Control | Reward | Core | Spill | Edge | Late | Charge | Regimes over ≥2 ceilings |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for name in controls:
    rows,m,raw=parse(name)
    assert stamp(raw,'reward')==0
    if not rows:
        assert 'transfer reproduction' in raw
        report+=line(name,'0.0',*['blocked']*5,'n/a')
        continue
    assert len(rows)==12
    failures=[[j for j in range(5) if row[j]>limits[1][j]] for row in rows]
    count=sum(len(f)>=2 for f in failures)
    report+=line(name,'0.0',*[f'{v:.8f}' for v in m[0]],count)
    if name==controls[-1]:
        strong=count
        assert strong>=4 and sum(x>y for x,y in zip(m[0],limits[0]))>=2
report+='''
Columns show pooled errors. The starter and standalone estimator fail transfer reproduction before any scoring. Static uses normalized masked spatial smoothing and first-frame subtraction. Robust sparse uses all three frames, the sheet operator, sparse LU, nonlinear forward correction, a jointly fitted affine optical baseline, Huber clipping, positivity, sparsity and curvature penalties. The strongest control adds contact detection and robust damped simultaneous fits of center, amplitude and individual circular radius with repeated nonlinear physical correction. Direction-dependent contact shapes are a meaningful distinction even after accounting for anisotropic tissue and optical blur.

| Regime index | Strong control failed ceilings |
|---|---|
'''
for i,f in enumerate(failures):
    report+=line(i,', '.join(['Core','Spill','Edge','Late','Charge'][j] for j in f) or 'none')
report+='\nThe controls establish numerical discrimination. A blind frontier-agent trial has not been run.\n'
(a/'A-REPORT.md').write_text(report)
status={k:seed[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],
 real_system_mechanisms=['Packed tree agglomeration and bilinear transfer','Inherited two-level PCG for insulated Q1 cardiac propagation','Nodal ionic current and recovery','Noisy optical pacing inversion and delayed replay'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
