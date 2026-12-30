import re, json
from pathlib import Path
base = Path(__file__).resolve().parent
t = base.parents[1]/'tasks'/base.name
def log(name):
    return (base/'results'/(name+'.log')).read_text()
def vector(s,group):
    return list(map(float,re.search('^'+group+r' ([0-9. ]+)',s,re.M)[1].split()))
def reward(s):
    return re.search('^[01]\\.0$',s,re.M)[0]
def fp(s):
    return re.search('prediction sha256 ([a-f0-9]+)',s)[1]
def fmt(row):
    return ' / '.join(f'{x:.6f}' for x in row)
def stats(s):
    return [vector(s,str(i)) for i in range(12)]
a,b = log('oracle1'),log('oracle2')
assert reward(a)==reward(b)=='1.0' and fp(a)==fp(b) and stats(a)==stats(b)
limits = []
for line in (t/'environment/CONTRACT.md').read_text().splitlines():
    if line.startswith('| ') and line.endswith(' |') and '0.' in line:
        limits.append(tuple(map(float,line.split('|')[-3:-1])))
assert len(limits)==5
caps = [x[1] for x in limits]
def failures(s):
    return [[idx for idx,(x,y) in enumerate(zip(row,caps)) if x>y] for row in stats(s)]
control = log('strong_competent_baseline')
failed = [i for i,r in enumerate(failures(control)) if len(r)>=2]
assert len(failed)>=4 and sum(x>y for x,(y,_) in zip(vector(control,'pooled'),limits))>=2
print('strong failure ids',failed)
names = ['Tissue RMS','Interface P95','Log volume','Round trip','Bending']
rows = []
for name,pooled,worst,(p,w) in zip(names, vector(a,'pooled'), vector(a,'worst'),limits):
    pm,wm = 100*(1-pooled/p),100*(1-worst/w)
    assert 15<=pm<=24 and 15<=wm<=24
    rows.append(f'| {name} | {pooled:.8f} | {p} | {pm:.2f}% | {worst:.8f} | {w} | {wm:.2f}% |')
print(*rows,sep='\n')
controls = ['nop','standalone_bypass','decoupled_or_static','symmetric_demons','strong_competent_baseline']
out = []
for name in controls+['oracle1','oracle2']:
    s=log(name)
    if name in controls:
        assert reward(s)=='0.0'
    if 'pooled' in s:
        miss = failures(s)
        counts = ' / '.join(str(sum(i in x for x in miss)) for i in range(5))
        out.append(f"| {name} | {reward(s)} | {fmt(vector(s,'pooled'))} | {counts} | {sum(len(f)>=2 for f in miss)} | {min(x[-1] for x in stats(s)):.8f} |")
    else:
        assert 'NotImplementedError' in s
        out.append(f'| {name} | 0.0 | missing paired projection | n/a | n/a | n/a |')
print(*out,sep='\n')
seed=json.loads((base/'seed_spec.json').read_text())
assert log('ablate').strip().endswith('False')
assert log('audit').startswith('torch.Size([2, 3, 16, 16, 16]) cuda:0')
image=re.search('writing image sha256:([0-9a-f]+)',log('build'))[1]
runtime=[float(re.search(r'real\s+0m([0-9.]+)s',s)[1]) for s in (a,b)]
resources=[list(map(int,re.search('GPU reserved (\\d+) allocated (\\d+) cgroup peak (\\d+)',s).groups())) for s in (a,b)]
gpu,alloc,mem=map(max,zip(*resources))
assert max(runtime) <=120 and max(runtime)*4<=600 and gpu<=2**31 and gpu+mem<=3*2**30
regimes = ['MR shading','MR thick slices','MR focal cavity and expansion','MR large rotation, shift and ghost','MR drift with noise and focal cavity','MR displacement with signal void','CT respiratory excursion','CT rotation and streaks','CT thick slices and nonuniform organ excursion','CT contrast change and large shift','CT slice drift and high noise','CT vascular attenuation change and local strain']
detail = []
for i,(title,ref,miss) in enumerate(zip(regimes,stats(a),failures(control))):
    detail.append(f"| {i} | {title} | {fmt(ref[:5])} | {ref[-1]:.6f} | {', '.join(names[k] for k in miss) or 'none'} |")
report=f"""# Private Role A report

## Decision and scope

Ready for independent evaluation. This task isolates the deformable registration decoder from the pinned software on cropped paired volumes. The source map, citation and changes are in PROVENANCE.md. The hardware and memory limits motivated evaluating pair-specific inference instead of full-size network training. The evaluation covers synthetic images with known correspondence. It does not establish performance in patients or predict the outcome of a live frontier-agent trial.

## Execution and coupling

The submitted pair of extracted modules must supply appearance features and turn multiple local displacement estimates into a stationary residual velocity. The fixed decoder invokes the native forward kernel, softmax and coordinate projection for each of 13 updates per pair. It executes the original vector integrator with five squarings, trilinear resampling, composition and displacement rescaling. Both directions run in one CUDA batch. The engine checks shape, device, finiteness and input mutations. Frozen source digests and a zero-mode intervention on each level's first call make the integration observable. The test harness imports the decoder directly. There is no prediction file interface.

The reference uses raw and contrast-normalized patch comparisons, per-pair search along the consensus displacement, robust gain-compensated local normal equations, field transport between directions, spatial regularization and nonlinear cycle correction. Accuracy pushes against curvature, expansion error and consistency under interpolation. A single smooth translation can suppress bending and cycle error while missing local motion. Overfitting noisy boundaries also disrupts internal tissue deformation.

The test generator renders six brain and six abdominal pairs, including ventricles, tissue layers, lesions, liver, spleen, kidneys, vessels and independent scanner corruption. It samples opposite half-time flows about a common tissue frame and derives dense targets by full-time integration. Directional masks use valid corresponding tissue and internal interfaces. All target Jacobians are checked. The grader computes physical endpoint error, tail error at interfaces, log-volume discrepancy, inverse consistency and bending in float64. Positive sampled determinants everywhere are mandatory. This finite-difference check cannot certify a continuous diffeomorphism.

The initial short-motion pilot could meet numeric thresholds with disabled matching. Four larger excursions and a global distance search in both the oracle and strong baseline addressed this. In the final private ablation, suppressing the GPU mode output and deliberately skipping only the dependency audit gives pooled RMS **0.69394346** and interface P95 **1.44893262**, failing both pooled limits plus three worst-case limits. See results/ablate.log. Normal scoring would reject this change at the first intervention.

## Calibration

Headroom is 100 × (limit − measured) / limit. All ten numbers fall in the requested interval. All are error ceilings. The discrete conditions and infrastructure limits are listed separately.

| Axis | Oracle mean | Mean limit | Headroom | Oracle max | Pair limit | Headroom |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

| Additional constraint | Oracle evidence | Result |
|---|---|---|
| Strictly positive determinant | minimum {min(v[-1] for v in stats(a)):.8f} across 24 fields | 0 folds |
| Valid interface, CUDA and first-call dependence | 12 pairs, 36 level audits, 156 native matching calls | pass |
| Reproducibility | both full predictions SHA-256 `{fp(a)}` | identical bytes |
| GPU reservation ≤ 2 GiB | {gpu/2**20:.1f} MiB peak PyTorch reserved, {alloc/2**20:.1f} MiB allocated | pass |
| Working budget ≤ 3 GiB | cgroup peak {mem/2**20:.1f} MiB, cgroup plus reserved {(mem+gpu)/2**30:.3f} GiB | pass |
| Verifier 600 seconds, target ≤120 seconds | clean containers {runtime[0]} and {runtime[1]} seconds including startup and installation | {600/max(runtime):.1f}× timeout margin |

The resource figures use cgroup v2 memory.peak and the CUDA allocator. Their sum can double-count unified memory and is an estimate, not a dedicated driver VRAM measurement. The gate used two CPUs and 3 GiB memory with no additional swap, stricter than the Harbor manifest's 4096 MB. The verifier enforces the allocator ceiling. Time is a timeout only.

## Round-zero controls

The metric order below is tissue RMS, interface P95, absolute log-volume error, round trip, bending. Counts are the number of individual pairs exceeding each cap. All full numeric controls also fail **all five pooled ceilings**. Per-run logs retain eight-decimal values.

| Run | Reward | Means | Per-axis counts | Pairs failing ≥2 | Min J |
|---|---:|---|---|---:|---:|
{chr(10).join(out)}

The untouched starter and an independent phase-correlation solver both leave the required projection unfinished. The latter computes the correct forward and reverse two-voxel translation on its own probe. Fixed fusion mixes both appearance heads with spatial averaging. The additional demons control uses local bias correction, physically scaled symmetric forces, elastic smoothing and inverse correction. The strongest control uses the oracle's patch representation, a coarse translation search, local illumination correction, spacing-aware regularized least squares with three CG steps for the 3×3 systems, transported bidirectional updates, smoothing and cycle projection. It is finite, fold-free and passes the native dependency checks. It fails at least two limits in {len(failed)} regimes.

| ID | Stress | Oracle errors | Min J | Strong baseline exceeded |
|---:|---|---|---:|---|
{chr(10).join(detail)}

## Reproduction

From the authoring directory run `./gate.sh`, `./audit.sh`, `./ablate.sh`, `python3 handoff.py` and `python3 summarize.py`. The image is `bmebench-a-{base.name}:dev`, ID `sha256:{image}`. The gate uses docker build with network disabled and disposable docker run containers with --gpus all and --network none on ARM64 GB10. The Harbor-compatible test entrypoint runs inside the main container. No Harbor agent trial was performed. The public smoke and a separate native-vs-direct tensor check passed, with maximum absolute errors of 9.54e-7 for scores and 4.77e-7 for displacements. Earlier exploratory runs are isolated under calibration. Only results/ records the final gate.
"""
(base/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=base.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=True,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['CUDA 3D multi-head neighborhood correspondence','pyramid residual velocity fusion','stationary velocity integration and bidirectional deformation composition','physical tissue correspondence, Jacobian and cycle verification'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failed))
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
