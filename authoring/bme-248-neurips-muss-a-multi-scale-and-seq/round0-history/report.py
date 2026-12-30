import json, pathlib, re, ast
a=pathlib.Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
spec=json.loads((a/'seed_spec.json').read_text())
v=a/'verified'
def log(name):
    return (v/(name+'.log')).read_text().splitlines()
def metric(rows,key):
    return list(map(float,next(x for x in rows if x.startswith(key+' ')).split()[1:]))
def row(values):
    return '| '+' | '.join(map(str,values))+' |\n'
def fmt(values):
    return [f'{x:.8f}' for x in values]
dev,blind=log('dev1'),log('blind1')
names=['Frame error','Sparse state','Expression RMS','Miss','False edge']
s='''# Role A report

## Scope and evidence

The task reconstructs spatial single-cell multiome measurements on ARM64 CPU. The GPU-capable base runs offline with no device request or extra installations. The frozen reduced-width instrument uses synthetic, sequence-derived features. This is a benchmark extension of single-cell accessibility to expression inference. No human data, checkpoint reproduction, clinical claim, causal inference or training convergence is involved. The provenance record maps the exact operators.

Each suite comprises 12 regimes × 8 independently generated atlases × 160 fields, giving 15,360 fields, 552,960 anchor cells and 46,080 unknown RNA transforms. Each field has three partially overlapping targeted RNA rounds. The hidden observation model varies tissue domain scale, isolated cells, anisotropy, ambient mixing, feature bias, shared depth and local loss. Regimes 0–11 respectively emphasize baseline sparsity, weak chromatin with deep RNA, weak RNA, infiltration, elongated domains with strong gain variation, background contamination, contiguous capture failure, strong shared depth variability, fragmented domains under gain variation, weak shared depth, mixed interference and small domains with washout.

The calibrated upstream instrument constructs state-specific transcript compositions on both sides of the test. The scorer loads only hash-checked source for the hidden forward model. The candidate runs in a separate Python process, receiving numeric arrays without labels. It must implement the new method inside the real encoder. A hook checks the ordered full-atlas input and an exact replay of the frozen model output. Both radial expansion and log-distance decay, a full peak layer, four directional cross-attentions in two residual blocks and the positive count head execute. See verified/audit.log for the observed calls, coordinate round trips for all 72 codes and distance checks. This checks execution and interface integrity. It cannot prove arbitrary submitted code uses every intermediate value.

The reference alternates feature-response calibration and count likelihood estimation. It compares all six view pairs, including overlap beyond the anchor, combining local state evidence, spatial context and shared depth. It marginalizes a 72³ joint pose distribution separately for each field. Weighted registered likelihoods feed a spatial model with an independent mobile-cell component. Cavity messages give both state marginals and edge disagreement probabilities. These compete on boundary misses versus spurious cuts and on local recovery versus aggregate expression. No fitted weights, oracle-only inputs or inverse copies of the phantom are used.

## Acceptance evidence

Headroom is 100 × (ceiling − score) / ceiling. The worst column uses the maximum regime score on each axis. A hard invariant admits zero violations. Error values in the report reproduce logged precision. The grader compares unrounded values.

'''
bounds=[list(map(float,r)) for r in re.findall(r'^\| [^|]+ \| ([0-9.]+) \| ([0-9.]+) \|$',(t/'environment/CONTRACT.md').read_text(),re.M)]
assert len(bounds)==5
s+='| Lock | Axis | Ceiling | Dev | Margin | Independent | Margin |\n|---|---|---:|---:|---:|---:|---:|\n'
for index,key in enumerate(['avg','max']):
    for i,(name,x,y) in enumerate(zip(names,metric(dev,key),metric(blind,key))):
        b=bounds[i][index]
        margins=[100*(1-z/b) for z in (x,y)]
        print(key,name,*margins)
        s+=row([key,name,b,f'{x:.8f}',f'{margins[0]:.2f}%',f'{y:.8f}',f'{margins[1]:.2f}%'])
s+='''
All 96 batches per run must satisfy shape, finite values, unit simplex within 1e-5, exact exterior zeros, valid integer transforms and frozen forward replay. Both suites had zero violations. The pooled and single-regime ceilings apply simultaneously. The first four-atlas pilot exposed excessive variability in the worst frame rate. The final design doubles the independent atlases per regime. The fresh seed was run after freezing that change and the score limits.

| Suite | Seed | Run | Score | Seconds | Cgroup GiB |
|---|---:|---:|---:|---:|---:|
'''
seconds=[]
for mode,seed in [('dev',475631),('blind',39182567)]:
    assert log(mode+'1')[:14]==log(mode+'2')[:14]
    for run in [1,2]:
        lines=log(mode+str(run))
        assert lines[-1] in ('1.0','True')
        dt=float(lines[14].split()[1])
        peak=int(lines[16].split()[-1])/2**30
        assert peak<3 and dt<=120
        seconds.append(dt)
        s+=row([mode,seed,run,'1.0',dt,f'{peak:.3f}'])
s+=f'''
Both runs agree on all 12 logged regime rows and both summaries in each suite. The 600 s timeout is {600/max(seconds):.1f}× the slowest measured suite evaluation. Timings include worker startup, phantom creation, inference, scoring and shutdown. The initial grader interpreter import and shell startup are outside this timer. The cgroup high-water mark includes both processes. No GPU memory is used.

## Mechanical controls

| Control | Frame | Sparse state | Expression | Miss | False edge | Reward |
|---|---:|---:|---:|---:|---:|---:|
'''
controls=['nop','standalone_bypass','linked_bypass','decoupled_or_static','strong_competent_baseline']
for label in controls:
    lines=log(label)
    assert lines[-1]=='0.0'
    numbers=fmt(metric(lines,'avg')) if any(x.startswith('avg ') for x in lines) else ['—']*5
    s+=row([label]+numbers+['0.0'])
s+='''
The untouched method and standalone predictor leave the required extension unimplemented. A further wired predictor returns valid arrays without invoking the instrument and is rejected by the forward hook. The static solver uses a calibrated ATAC posterior and neighboring marginal disagreements. The strong solver corrects ambient and shrinks per-feature response estimates. It computes normalized multinomial likelihoods, iterates spatial smoothing, scans all 72 frame codes with a log-overlap and depth score, then performs two alternating re-registration sweeps against the other three aligned channels before fusion and edge estimation. Its pooled frame, sparse-state and boundary miss errors exceed their limits.

| Regime | Frame | Sparse state | Expression | Miss | False edge | Failed local limits |
|---|---:|---:|---:|---:|---:|---|
'''
failed=[]
for i,line in enumerate(log(controls[-1])[:12]):
    scores=list(map(float,line.split()[1:]))
    bad=[n for n,x,b in zip(names,scores,bounds) if x>b[1]]
    if len(bad)>=2: failed.append(i)
    s+=row([i]+fmt(scores)+[', '.join(bad) or 'none'])
assert len(failed)>=4
s+=f'''
Two or more local limits failed together in {len(failed)} regimes ({', '.join(map(str,failed))}). No live frontier-agent trial was performed.

## Reproduction

Use ./run build, ./confirm dev, ./confirm blind and ./controlcheck from this directory. The ordinary suite uses tests/test.sh and its reward file. The independent suite calls the same grade.run with a fresh seed and records the boolean return. Run ./run python3 /controls/audit.py for operator and frame checks. Each invocation uses the approved image, isolated network, two cores, four thread caps, 3 GiB memory with swap disabled and automatic removal. See verified/ for raw records. The private MIT notice accompanies the authoring package and must travel with source redistribution.
'''
(a/'A-REPORT.md').write_text(s)
state=dict(status='ready_for_b',task_id=a.name,subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['ordered peak self-attention','genomic distance bias and bidirectional peak-gene exchange','positive gene count readout','multi-round spatial registration','cell-state and boundary inference'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failed))
(a/'A-STATUS.json').write_text(json.dumps(state,indent=2)+'\n')
