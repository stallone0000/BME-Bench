from pathlib import Path
from hashlib import sha256
import ast, json, re
base=Path(__file__).resolve().parent
spec=json.loads((base/'seed_spec.json').read_text())
T=base.parents[1]/'tasks'/spec['task_id']
V=T/'tests'
source=(V/'grade.py').read_text()
limits=[ast.literal_eval(re.search(r'^'+key+r' = np.array\((.+)\)',source,re.M)[1]) for key in ('POOL','CAP')]
labels=['Spectrum','Detail','APT','NOE','MT','Acquisition']
suites={'dev':5031,'fresh':4004893560,'blind':3525143174}
for i,name in enumerate(labels):
    row=next(l for l in (T/'environment/CONTRACT.md').read_text().splitlines() if l.startswith('| '+name+' |'))
    assert [float(x) for x in row.split('|')[-3:-1]]==[k[i] for k in limits]
for label,seed in list(suites.items())[1:]:
    for p in V.iterdir():
        assert (base/(label+'-tests')/p.name).read_text()==p.read_text().replace('evaluate(5031)',f'evaluate({seed})')

lines=[]
write=lines.append
write("""# Role A engineering report

## Scope and execution

The linked full text and verified Git checkout are mapped in PROVENANCE.md. No prior B or C report existed. The seed requests imaging-gpu. The authorized imaging image runs this reduced deterministic inverse problem comfortably on two CPU cores, so the Harbor task reserves zero GPUs. No compose override, package install, private patient data, external fitting toolbox, model download or network call is needed. The local Harbor 0.28.0 Task constructor validated the bundle. All timings and rewards below are direct Docker runs of the Harbor scripts.

Each case contains a synthetic brain section with white and gray matter contrasts, ventricular fluid, focal changes, spatially varying water linewidth, residual B0 and unsaturated signal. The generator varies tissue correlation length, focus count, noise, translation range and trajectory, missing pixels and strips, field strength and ghost contamination. A regime contains three independent slices with grids of 44 × 48 or 48 × 46. The 97-frequency reference cube alone occupies about 1.6 MiB in double precision. Only 21, 29 or 39 frames, their validity masks, calibration, M0, noise level and inaccurate navigators enter the solver. No target or lesion mask is supplied.

The scanner fits an extended upstream INR class. The reference uses robust translation alignment with multiple initial displacements, estimates circular ghosts from background violations, and jointly optimizes the six-channel tissue field and translations by differentiating a masked robust scanner residual plus anatomically weighted spatial penalties. Relative changes in B0 are penalized independently of reference contrast. The reference uses the extracted upstream pool kernel at every objective evaluation. It does not train the paper's full hash network. Its fixed physical decoder permits direct quantitative map assessment. No stochastic convergence is required.

The grader loads the two byte-checked physical modules separately from the worker. The worker calls networks.INR.fit_scan and emits two typed arrays per scan. Every submitted field goes through PoolBank.forward on 97 offsets and the released nd_linear_interp on measured offsets. Fixed profiles use half of the input FWHM. The comparison path synthesizes targets with independent NumPy profiles and SciPy order-one shifts. No candidate-supplied volume, metric or reward is accepted. The upstream sampling lists are also on the generator path. The worker separation guards against accidental in-process changes. It is not a security boundary against an agent with root in the same container.

## Calibration and repeatability

The initial scalar-alignment fit could remain on the wrong side of a pixel boundary. A coarse two-axis search fixed the resulting scanner error. Ghost correction removed substantial metabolite bias. After development, the first independent suite passed but had excess headroom on two worst-regime measures. Limits were tightened and a separate blind seed was drawn after the final freeze. No synthesis parameters are passed to the fitter. Each private test tree differs from the shipped grader only by seed. The locked runs below include two new runs on all three suites.

All six errors use the public 1000 × RMSE convention. Headroom is 100 × (limit − error) / limit. Worst means the largest of twelve regime means for each axis. Pooled and worst are binding independently. Rows show error and headroom.

| Lock | Axis | Limit | Dev | First independent | Post-freeze blind |
|---|---|---:|---:|---:|---:|""")

def load(label):
    s=(base/f'locked-{label}.log').read_text()
    assert 'reward ' in s, label
    return s

def vector(s,key):
    return [float(x) for x in re.search('^'+key+r' \[([^\]]+)\]',s,re.M)[1].split()]

def get(s,key):
    return re.search('^'+key+r'\s+(\S+)',s,re.M)[1]

def seconds(s):
    m,r=get(s,'real').strip('s').split('m')
    return int(m)*60+float(r)

pairs=[]
for name in suites:
    a,b=[load(name+str(i)) for i in [1,2]]
    assert get(a,'digest')==get(b,'digest')
    assert a.split('real\t')[0]==b.split('real\t')[0]
    for s in [a,b]:
        assert get(s,'reward')=='1.0' and seconds(s)<120 and int(get(s,'peak'))<3*2**30
    pairs.append([a,b])
margins=[]
for key,cap in zip(['pooled','worst'],limits):
    for i,axis in enumerate(labels):
        entries=[]
        for a,b in pairs:
            x=vector(a,key)[i]
            margin=100*(1-x/cap[i])
            assert 15<=margin<=24,(key,axis,x,margin)
            margins.append(margin)
            entries.append(f'{x:.5f} ({margin:.2f}%)')
        write(f'| {key} | {axis} | {cap[i]:.2f} | '+' | '.join(entries)+' |')
write("""
| Suite and seed | Rewards | Verifier seconds | Peak cgroup MiB | Identical output SHA-256 in both runs |
|---|---|---|---|---|""")
for (name,seed),pair in zip(suites.items(),pairs):
    times=' / '.join(f'{seconds(s):.3f}' for s in pair)
    peaks=' / '.join(f'{int(get(s,"peak"))/2**20:.2f}' for s in pair)
    write(f'| {name} {seed} | 1.0 / 1.0 | {times} | {peaks} | `{get(pair[0],"digest")}` |')
slow=max(seconds(s) for pair in pairs for s in pair)
peak=max(int(get(s,'peak')) for pair in pairs for s in pair)
write(f"""
Observed headroom ranges from {min(margins):.2f}% to {max(margins):.2f}%. The slowest verifier took {slow:.3f} s, giving {600/slow:.2f}× timeout coverage. Maximum cgroup memory.peak was {peak/2**20:.2f} MiB, including both worker and scorer. GPU use was zero. Each digest covers the ordered double-precision tissue and pose output bytes across all 36 slices.

Hard checks are binary. All 36 slices per run passed array type, shape, finiteness, exact support, pose limits, pool bounds, attenuation sum, dense physical signal and integration checks. No percentage slack is assigned to binary requirements. Locked audit logs record 108 truth round trips with all six errors below 1e-9. Deliberate support, bound, pose, NaN, sum and shape mutations were rejected. Smoke passed. One schema-only fixture is public.

## Negative controls

Each control in a-controls ran in its own container on the development suite. Error columns follow the public contract order. A dash indicates rejection before output scoring.

| Control | Reward | Pooled errors | Failed pooled axes | Regimes failing at least two caps |
|---|---:|---|---:|---:|""")
for control in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    s=load(control)
    assert get(s,'reward')=='0.0'
    if 'NotImplementedError' in s:
        assert control in ['nop','standalone_bypass']
        write(f'| {control} | 0.0 | — | — | — |')
    else:
        values=vector(s,'pooled')
        bad=sum(x>t for x,t in zip(values,limits[0]))
        failed=sum(x>=2 for x in vector(s,'failures'))
        assert bad>=2 and failed>=4
        write(f'| {control} | 0.0 | '+', '.join(f'{x:.8f}' for x in values)+f' | {bad} | {failed} |')
write("""
The untouched workspace fails at the missing method. The standalone solver successfully writes both arrays on the smoke input but leaves the model unchanged and fails at the same call. Static fitting uses navigator alignment followed by fixed-width ridge inversion. The strong solver shares the reference's multistart alignment, robust refinement and ghost estimation. It solves a masked sparse graph-regularized deconvolution for each frame, fits all six parameters via confidence-weighted robust Gauss–Newton iterations with priors and adds bilateral anatomical shrinkage. It meets the pooled APT and NOE limits. Its separate inversions lose spatial and spectral fidelity and violate both spectral and acquisition limits in every regime.

| Regime | Spectrum | Detail | APT | NOE | MT | Acquisition | Caps failed |
|---|---:|---:|---:|---:|---:|---:|---:|""")
def rows(s):
    return [[float(x) for x in row.split()] for row in re.findall(r'\[([^\[\]]+)\]',s.split('scores ')[1].split('pooled')[0])]
strong=rows(s)
assert len(strong)==12
for i,row in enumerate(strong):
    n=sum(x>c for x,c in zip(row,limits[1]))
    write(f'| {i+1} | '+' | '.join(f'{x:.5f}' for x in row)+f' | {n} |')
write("""
## Reproduction and limits

Build the authorized dev tag using the task environment as context. Run trial.sh with a log stem and dev, fresh, blind or a control name. Locked logs preserve the original evidence. The helper disables networking and applies two cores, the four requested thread environment variables, 3 GiB memory and swap ceiling, and automatic container removal. The solution restricts small numerical kernels to one thread to reduce scheduling overhead. The status reflects mechanical discrimination against these controls. No frontier-agent solve rate or clinical performance has been measured. See PROVENANCE.md for upstream release and licensing caveats.""")
(base/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['Sparse CEST scan inversion with continuous four-pool spectral encoding','Joint motion and spatial field estimation with ghost contamination','Bilinear scanner projection and quantitative APT, NOE and MT mapping'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
