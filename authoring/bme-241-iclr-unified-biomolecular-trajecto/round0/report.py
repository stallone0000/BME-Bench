from pathlib import Path
import hashlib, json, re
a=Path(__file__).resolve().parent
ev=a/'evidence'
seed=json.loads((a/'seed_spec.json').read_text())
pool=[.413,.156,.201,.00429,.180]
worst=[.459,.165,.216,.00473,.195]
axes=['Frame','Internal','Motion','Contact','Gaps']
def load(name,reward):
    s=(ev/(name+'.log')).read_text()
    lines=s.splitlines()
    assert lines[-2]==reward,name
    mi,sec=re.search(r'real\s+(\d+)m([.\d]+)s',s).groups()
    t=int(mi)*60+float(sec)
    mem=int(lines[-1])/2**20
    assert mem<=3072
    if name in ('nop','standalone_bypass'):
        assert 'NotImplementedError: missing conditional decoder' in s
        return t,mem,[],[],[]
    assert lines[0]=='decoder interface OK'
    out=[line for line in lines if 'fails [' in line]
    assert len(out)==12 and all('valid True' in line for line in out)
    rows=[list(map(float,line.split()[1:6])) for line in out]
    agg=[list(map(float,line.split()[1:])) for line in lines if line.startswith(('mean ','peak '))]
    assert len(agg)==2
    return t,mem,*agg,rows
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
wrong=[load(name,'0.0') for name in controls]
labels=['dev-1','dev-2','fresh-1','fresh-2']
runs=[load(n,'1.0') for n in labels]
for i in (0,2):
    assert runs[i][2:]==runs[i+1][2:]
assert max(r[0] for r in runs)<120
s="""# Round 0 engineering report

## Scope and integration

Each suite spans 120 independent four-helix systems and 17,280 transitions at a lag of 100 ps. Every system has its own soft modes, static structural ensemble, damped inertial dynamics with changes of stiffness and moving equilibrium, and a new proper observation pose per transition. The 12 regimes vary damping, well changes, point dropout, impulsive noise, diffusion strength, time bias and coherent displacement. Blocks of complete chain loss coincide with registration faults on a second chain. Increasing temporal smoothing can suppress genuine motion. A rigid reconstruction can match a frame while missing inter-chain contacts, and excessive reliance on the observed chains can degrade reconstruction of an occluded one.

This tests conditional recovery on a coarse protein phantom. It does not reproduce full atomistic simulations, neural pretraining, or the paper's reported performance. The upstream Gaussian bridge sampler generates the intermediate data on CPU. The original matcher class is extended inside the workspace. The fixed parent process pins and executes the original source prefix, checks field consistency, evaluates the upstream drift and applies the terminal update. Proper alignment uses the upstream geometry routine. The worker receives arrays for one case at a time. No endpoint labels are sent. This process separation is for scoring integrity and is not a sandbox for malicious submissions.

The oracle fits a quadratic embedding to structural samples and solves a sequence of weighted registration and temporally coupled coordinate updates. It uses robust point weights, comparisons with leave-one-chain-out poses, and a chain-level translation test. A banded solver combines adjacent observations with velocity and acceleration penalties. Per-chain rigid projection preserves geometry. The reference needs no knowledge of the exact private motion directions, transition seeds, fault labels or regime IDs.

## Mechanical checks

Harbor 0.28.0 loaded the task configuration. Validation used the required tagged ARM64 Docker image directly, offline, two CPUs and a 3 GiB cgroup with two-thread library limits. CPU execution needs no GPU reservation. The private run and validate scripts record commands. The evidence directory stores the build and complete per-regime raw logs. The fresh run changes only the seed base from 89176 to 4501239 in a temporary verifier copy after freezing the algorithm and ceilings. All 120 cases are regenerated, with independent ensembles, motion paths, poses, masks and sampled bridge noise. The same physical families are used. No frontier model trial was performed.

| Run | Reward | Verifier elapsed s | Cgroup peak MiB |
|---|---:|---:|---:|
"""
for label,run in zip(labels+controls,runs+wrong):
    s+=f"| {label} | {float(label in labels):.1f} | {run[0]:.3f} | {run[1]:.2f} |\n"
s+=f"""
The slowest oracle leaves {600/max(r[0] for r in runs):.1f}× timeout headroom. Repeats match exactly for all 60 regime values and both reductions. Each oracle suite passes every discrete lock, with 120/120 well-formed field pairs, 17,280/17,280 finite and geometrically valid endpoints, and 12/12 passing regimes. The required count of violations is zero. Percentage headroom is undefined for zero-tolerance checks.

## Quantitative locks

Headroom is 100 × (ceiling − measured error) / ceiling. Worst is the maximum regime mean per axis. Contact values are fractions. The remaining values are in Å.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for k,limits in enumerate([pool,worst]):
    for j,cap in enumerate(limits):
        d,f=[r[k+2][j] for r in runs[::2]]
        h,g=100*(1-d/cap),100*(1-f/cap)
        assert 15<=h<=24 and 15<=g<=24,(k,j,h,g)
        s+=f"| {['Pooled','Worst'][k]} | {axes[j]} | {cap} | {d:.8f} | {h:.2f}% | {f:.8f} | {g:.2f}% |\n"
s+="""
## Control failures

The untouched starter raises at the required method. The standalone control installs a separate CLI containing the full reconstruction algorithm but leaves that method untouched. Both receive zero before numerical scoring. The static control aligns the reference directly to each visible intermediate sample. The strong control uses the correct bridge noise variance, a learned three-dimensional linear structural subspace, iterated proper pose estimation, redescending robust reweighting, a banded trajectory smoother combining both temporal neighbors, and rigid projection. Both numerical controls pass the field and geometry checks.

| Control | Frame | Internal | Motion | Contact | Gaps | Failed pooled axes |
|---|---:|---:|---:|---:|---:|---|
"""
for label,r in zip(controls[2:],wrong[2:]):
    s+='| '+label+' | '+' | '.join(f'{x:.8f}' for x in r[2])+' | '+', '.join(axes[i] for i,x in enumerate(r[2]) if x>pool[i])+' |\n'
s+="""
| Regime | Strong control errors above the regime limits |
|---:|---|
"""
count=0
for k,row in enumerate(wrong[-1][-1]):
    fails=[axes[i] for i,x in enumerate(row) if x>worst[i]]
    count+=len(fails)>=2
    s+=f"| {k} | {', '.join(fails)} |\n"
assert count>=4
s+=f"\nStrong control fails at least two axes in {count}/12 regimes. Per-case input labels are never part of the public smoke. See PUBLIC-HANDOFF.md for artifact digests and PROVENANCE.md for the section mapping and attribution record.\n"
(a/'A-REPORT.md').write_text(s)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Gaussian latent encoding and conditioned stochastic bridge drift','Rigid Cα chain motion with changing elastic modes','Joint pose and masked trajectory inference','Inter-chain contact and lag-displacement evaluation'],wrong_controls_failed=len(wrong),strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2,ensure_ascii=False)+'\n')
