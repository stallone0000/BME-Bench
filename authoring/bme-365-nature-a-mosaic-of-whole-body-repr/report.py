from pathlib import Path
from handoff import a,t,limits
import re,json

logs = a/'runs'
def parse(s):
    regs=[list(map(float,l.split()[2:])) for l in s.splitlines() if l.startswith('regime ')]
    assert len(regs)==12
    pooled=list(map(float,re.search(r'pooled (.+)',s)[1].split()))
    worst=list(map(max,zip(*regs)))
    for i,v in enumerate(pooled):
        assert abs(v-(sum(r[i]**2 for r in regs)/12)**.5)<1e-10
    return pooled,worst,regs
def log(c):
    return (logs/('final-'+c)).read_text()
def score(s):
    r=re.findall('reward ([01].0)',s)
    assert len(set(r))==1
    return float(r[0])
def timer(s):
    m,ss = re.search(r'real\s+(\d+)m([0-9.]+)s',s).groups()
    return 60*int(m)+float(ss)
def mem(s):
    return int(s.strip().splitlines()[-1])/2**20
dev=[log('oracle'),log('oracle2')]
stress=(logs/'stress').read_text().split('suite 871203\n')[1:]
assert len(stress)==2
assert parse(dev[0])==parse(dev[1]) and parse(stress[0])==parse(stress[1])
assert all(score(s)==1 for s in dev+stress)
assert max(map(timer,dev+stress))<120 and max(map(mem,dev+stress))<3072
data=[parse(s) for s in (dev[0],stress[0])]
names=['Attempt probability','Latency (bins)','Side','Action','Interaction','Cross-half summary']
write=[]
def emit(x):write.append(x)
emit('''# Role A validation

## Scope and mechanism

Stage 0 passed. See PROVENANCE.md for the paper version, evidence and line-level mapping. The target is an offline extension of the bilateral arm population analysis in Fig. 5. The official repository includes a native Python implementation of its central marginalization. The experiment starts after threshold extraction, uses no participant recordings and makes no clinical performance claim. No GPU, proprietary tools, weights, installation or internet access are required.

Each recording presents 256 attempts from 16 conditions on a 64-channel array. The 20 ms observations include pre-Go data, censored contacts, Poisson shot noise, drift, correlated background, gain changes and local bursts. A latent switch can reverse arm or action. A shared onset shifts both recruitment and selective dynamics. The phantom synthesizes latent half-specific tuning fields before producing counts. It preserves joint-space alignment, splits acquisition into halves and carries movement-independent side coding and action-specific side contrasts through time. These are engineered stressors, not measured human error rates.

The worker receives only observations over fixed-size binary pipes and calls Population.analyze in the supplied module. Both implemented hooks surround the upstream factor operator. The oracle estimates a nuisance subspace, uses a recruitment edge to align epochs, fits temporal modes to the resulting components, updates trial assignments with leave-one-out centroids and refines timing with out-of-half contrasts. It estimates pooled and half-specific factor amplitudes separately. Excess pooling sacrifices drift, whereas independent fits amplify noise and distort cross-half energy. The grader separately checks the exact upstream prefix and runs its factor decomposition again on every prediction and latent target. No output file or alternate entry point is consumed.

## Grading evidence

Each run has 12 regimes of 12 independent arrays. Losses are rooted after averaging. Caps apply to pooled errors and to every regime. Headroom below is 100 × (cap − error) / cap. Worst denotes the maximum across regimes for each axis. The limiting regime can differ by axis. Values are displayed rounded and checked at full precision.

|Gate|Axis|Cap|Dev|Margin|Stress|Margin|
|---|---|---:|---:|---:|---:|---:|''')
for typ in [0,1]:
    for i,n in enumerate(names):
        cap=limits[typ][i]
        vals=[q[typ][i] for q in data]
        gaps=[100*(1-v/cap) for v in vals]
        assert all(15<=g<=24 for g in gaps),(typ,n,gaps)
        emit(f"|{['Pooled','Worst'][typ]}|{n}|{cap}|{vals[0]:.6f}|{gaps[0]:.2f}%|{vals[1]:.6f}|{gaps[1]:.2f}%|")
emit('''
The discrete checks are mandatory in every session. Both suites passed all 144 sessions in both runs, including module integration, shapes, finite values, simplex, latency, centering and range checks. No fractional credit is available. Independent checks in audit.py confirmed a zero error for latent targets and agreement with a direct factor calculation to 1.12e-15 or better. They also checked geometry independently and rejected six invalid predictions.

## Controls

The untouched starter and the independently implemented decoder both reach the starter's unimplemented hook. The static control uses masked block centering, temporal smoothing, fixed alignment and cue averages. The strong control rejects bank artifacts, estimates fractional change times, removes low-rank background, iterates a leave-one-out discriminant with cue priors and shrinks marginal responses across halves. Both numerical controls return admissible outputs for the entire suite.

|Run|Reward|Attempt|Lag|Side|Action|Interaction|Summary|Regimes exceeding a cap|Regimes exceeding ≥2|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for c in controls+['oracle']:
    s=log(c)
    assert score(s)==float(c=='oracle')
    if c in controls[:2]:
        assert 'NotImplementedError' in s
        emit(f'|{c}|0.0|—|—|—|—|—|—|Interface failure|—|')
        continue
    p,w,r=parse(s)
    fails=[sum(v>m for v,m in zip(row,limits[1])) for row in r]
    emit(f'|{c}|{score(s)}|'+''.join(f'{v:.6f}|' for v in p)+f'{sum(x>0 for x in fails)}|{sum(x>=2 for x in fails)}|')
    if c==controls[-1]:
        strong=r
        killed=sum(x>=2 for x in fails)
        assert killed>=4 and sum(v>m for v,m in zip(p,limits[0]))>=2
emit('''
## Regime results

The two oracle columns show each regime's largest fraction of any applicable regime cap. Values at most one pass. The last column lists all regime caps broken by the strong control.

|ID|Primary stress|Dev|Stress|Strong control failures|
|---|---|---:|---:|---|''')
regimes=['Weak interactions','Weak laterality','Interaction dominant','Half drift','High cue errors','Broad latency','Block drift','Shared background','Dropout','Bank bursts','Transient drive','Combined fatigue and drift']
for i,r in enumerate(regimes):
    frac=[max(x/m for x,m in zip(d[2][i],limits[1])) for d in data]
    broken=', '.join(n for n,x,m in zip(names,strong[i],limits[1]) if x>m)
    emit(f'|{i}|{r}|{frac[0]:.4f}|{frac[1]:.4f}|{broken}|')
emit('''
## Reproduction and limits

Use check.sh build, controls.sh nop standalone_bypass strong_competent_baseline decoupled_or_static oracle oracle2, then check.sh oracle 871203 871203. The task test script runs the dev suite with root seed 193207. Seed sequences append regime and replicate indices. The independent stress seed was first evaluated after fixing the inference code and phantom. Both passed initially. Calibration tightened the pooled attempt cap and the worst attempt cap and adjusted the worst latency cap for the requested margins. No solver, seed or signal generation changes were made after seeing the stress results. This validates repeatability on two synthetic suites. It does not establish a pass rate for human recordings or a specific frontier model.

Final runs used the requested ARM64 image tag with 2 CPUs, two math threads, no network, a 3 GiB cgroup memory limit and no swap allowance. The measurements include signal generation, worker and grading. Peak memory is cgroup memory.peak, cumulative for the two stress runs in one container. Runtime is diagnostic only. Both runs of each suite produced exactly identical full-precision printed scores across all regimes.

|Suite|Seconds|Peak MiB|600 s / elapsed|Reward|
|---|---:|---:|---:|---:|''')
for title,s in zip(['Dev 1','Dev 2','Stress 1','Stress 2'],dev+stress):
    emit(f'|{title}|{timer(s):.3f}|{mem(s):.1f}|{600/timer(s):.1f}×|{score(s)}|')
emit('''
Evidence is in runs/final-*, runs/stress, runs/audit and runs/build. The final public manifest is in PUBLIC-HANDOFF.md. The tests are private verifier files, excluded from the image context. The handoff checker parsed task.toml through Harbor, compared the numeric contract against the verifier and scanned the whole task tree for provenance and machine identifiers.''')
(a/'A-REPORT.md').write_text('\n'.join(write)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Intracortical threshold-crossing response alignment','Latent bilateral attempted-movement inference','Time-dependent side, movement and interaction marginalization','Cross-half signal power and homologous limb geometry'],wrong_controls_failed=4,strong_baseline_failed_regimes=killed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
