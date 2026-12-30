from stats import *
import json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
osuite=['devA','devB','freshA','freshB']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def log(n):
    return (a/'logs'/n).read_text()
def integer(n,key):
    return int(re.search(key+r' (\d+)',log(n))[1])
def reward(n):
    return re.search('reward ([01]\\.0)',log(n))[1]
def fails(n,kind='local'):
    return ast.literal_eval(re.search(kind+r' failures (\[.*\])',log(n))[1])
for n in osuite+controls:
    assert reward(n)==('1.0' if n in osuite else '0.0')
for n,m in [('devA','devB'),('freshA','freshB')]:
    assert read(n)==read(m)
    assert len(read(n)[0])==12
    assert not any(map(sum,fails(n)))
    assert not any(fails(n,'pool'))
for f in (t/'tests').iterdir():
    assert (a/'independent'/f.name).read_text()==f.read_text().replace('seed=187101','seed=810326087')
names=['Volume','Excess','Missing','Edges','Two views','Oblique']
regimes=['mild drift','elevated read noise','row and column offsets','random sample loss','impulsive detector errors','strong motion ghost','oblique pose','thin cortex','missing band','many openings','strong hardening','mixed degradation']
strong=controls[-1]
bad=fails(strong)
count=sum(sum(x)>=2 for x in bad)
pair=sum(x[1] and x[2] for x in bad)
assert pair>=4 and sum(fails(strong,'pool'))>=2
s='''# Round 0 engineering report

## Scope and execution

This task isolates calibrated two-view backprojection and geometry-conditioned refinement of normalized osseous attenuation. The official implementation contains a working ray marcher and feature fusion. The original data and learned reconstruction weights are unnecessary for this subproblem. See PROVENANCE.md for the source crosswalk and licensing caveat. There is no clinical performance claim. The synthetic skull is a low-resolution model of the vault with a basal opening, partial volume, thickness variation, local texture and uncertain suture locations. It does not represent full skull anatomy or a patient cohort.

The GPU kernel traverses a 40³ volume for 52² cone-beam rays per view. Camera transforms, trilinear integration, reverse scatter, the normalized differentiable lift and mean fusion execute in the graded path. The reference consumes the fused response to set exposure, projects 378 signed modes, searches joint motion hypotheses and iterates a robust joint system coupling both views to the same anatomy. It marginalizes the detector and other regions when scoring interval hypotheses, then propagates track and amplitude uncertainty into subsequent fits. Every region admits a closed state and 210 localized interval placements. Local errors have opposing signs. Filling gaps can hide underestimation but raises excess error. Fitting corrupted detector samples directly can damage the oblique projection and cortex.

The verifier imports only the core entry points, checks the scanner hashes, exercises CUDA forward and reverse responses and independently projects the result. The held-out camera and truth are verifier-only inputs. Deterministic fixed-point scatter avoids floating-point accumulation order effects. A separate random dot-product test of the forward operator and its adjoint had relative discrepancy 1.91e-7. The transpose was bitwise repeatable and matched the autograd result. Both starter and oracle passed the single shape smoke. See logs/scanner. The grader uses an in-process Python interface and assumes compliance with the prohibition on inspecting the verifier or changing the scoring process.

## Calibration and independent checks

An early independent-site design let an adaptive sparse solver approach reference quality. The final task requires localization among five nearby tracks in each curved region under two-position motion and nonlinear detector response. A first supplemental suite (64203713) revealed excess slack on two single-sign local ceilings. Regional checks now charge twice the edge error alongside the corresponding focal loss, retaining separate unadjusted pooled measures. Final limits and implementation were frozen before the new independent run. No clinician, patient dataset or external model was used in calibration.

Each run contains 12 × 12 independent acquisitions with NumPy seed entropy [root, regime, case] and a seeded Torch probe stream. The shipped root is 187101. The independent root is 810326087. Only this root changes. Both pairs matched on all printed regime means, full-precision pooled means, worst values and rewards across fresh containers. The independent check samples new anatomy, tracks, exposure, pose, corruption, masks and noise from the same stress families. No blind agent trial was run.

Headroom is 100 × (limit − error) / limit. Worst denotes the maximum graded regime mean for that axis. Only the worst excess and missing columns incorporate the edge charge. Quantitative locks are inclusive.

| Axis | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
'''
for which,index in [('cap',1),('worst',2)]:
    for k,(label,limit) in enumerate(zip(names,limits(which))):
        s+='| '+('Pool' if index==1 else 'Worst')+' '+label+f' | {limit:.5f} |'
        for n in ['devA','freshA']:
            val=read(n)[index][k]
            margin=100*(1-val/limit)
            assert 15<=margin<=24,(n,label,margin)
            s+=f' {val:.8f} | {margin:.2f}% |'
        s+='\n'
s+='''
## Hard checks and resource evidence

On each passing run all 144 outputs passed the shape, dtype, device, finite-value, exact outside-support zero, range and read-only checks. All 144 priors and all 12 probe sets passed the calibrated and fused forward and gradient comparisons. Zero violations allowed. These are binary checks with no percentage slack.

One ARM64 dev image, SM 121 CUDA code, GB10, offline Docker, two CPUs and a 3 GiB container cap. The runtime includes Python startup and the full test script. Container peak is memory.peak from cgroup v2. Device figures use PyTorch peak reserved memory. These counters can overlap on unified memory and exclude some driver allocations.

| Run | Reward | Seconds | 600 s multiple | Cgroup MiB | CUDA reserved MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
'''
for n in osuite:
    seconds=integer(n,'duration_ms')/1000
    peak=integer(n,'cgroup_peak')/2**20
    gpu=integer(n,'reserved')/2**20
    rss=integer(n,'rss_kb')/1024
    assert seconds<120 and max(peak,rss)+gpu<3072 and gpu<2048
    s+=f'| {n} | {reward(n)} | {seconds:.3f} | {600/seconds:.2f}× | {peak:.1f} | {gpu:.1f} | {rss:.1f} |\n'
s+='''
## Mechanical controls

The untouched starter lacks path calibration. The standalone control installs a complete working solver under a separate entry point and passes its own CUDA smoke while the graded import remains unchanged. The static control implements the calibrated lift, nominal hardening correction and robust regularized mode fit under static acquisition. The strong solver shares the reference scanner, analytic detector Jacobians, motion search, robust reweighting and joint two-view updates. It uses reweighted total variation, projects onto contiguous interval support, resolves lateral location from fitted track strengths, then jointly refits and debiases amplitudes. All controls are stored under a-controls.

| Control | Reward | First gate or pooled failures | Regimes failing at least two |
|---|---:|---|---:|
'''
for n in controls:
    summary='Calibrated lift' if n in controls[:2] else ', '.join(k for k,v in zip(names,fails(n,'pool')) if v)
    num='Not reached' if n in controls[:2] else str(sum(sum(row)>=2 for row in fails(n)))
    s+=f'| {n} | {reward(n)} | {summary} | {num} |\n'
s+=f'''
The strong baseline failed both signed regional locks together in {pair} regimes. In total {count} regimes failed at least two locks. The table lists unadjusted means and the actual failed regional checks.

| Regime | Volume | Excess | Missing | Edges | Two views | Oblique | Failed |
|---|---:|---:|---:|---:|---:|---:|---|
'''
for label,values,flags in zip(regimes+['Pooled'],read(strong)[0]+[read(strong)[1]],bad+[fails(strong,'pool')]):
    s+='| '+label+' | '+' | '.join(f'{x:.7f}' for x in values)+' | '+(', '.join(name for name,flag in zip(names,flags) if flag) or 'None')+' |\n'
s+='''
## Audit and replay

The contract fixes all frames, axes, units, indexing, sample centers, interpolation, terminal step, cutoff, padding, displacement sign, interval endpoints, masking, tie handling, norms and averaging order. Cases are static. No causal or cross-case information is available. The workspace exposes one small shape check. PUBLIC-HANDOFF.md covers anonymous public files. Logs contain the detailed run outputs.

From the repository root rebuild with the authorized tag and environment context. The private run-final script accepts devA devB freshA freshB and each control name. The independent-check script prepares an independent copy of tests with the requested root seed. The test scripts use the main container. Build with docker build -t bmebench-a-bme-179-miccai-psct-net-geometry-aware-ped:dev tasks/bme-179-miccai-psct-net-geometry-aware-ped/environment. The temporary dev tag is removed after verification.
'''
(a/'A-REPORT.md').write_text(s)
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=True,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['CUDA cone-beam trilinear integration and adjoint','Differentiable ray-length calibration and two-view feature fusion','Joint detector and motion correction','Anatomical refinement with uncertain curved suture support','Held-out oblique projection validation'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
