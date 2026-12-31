from pathlib import Path
import json,ast,re,hashlib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
source=(t/'tests/grade.py').read_text()
seed=json.loads((a/'seed_spec.json').read_text())
other=(a/'independent/grade.py').read_text()
num=re.search(r'^SEED = (\d+)',other,re.M)[1]
assert other.replace(num,'674291')==source
for f in (t/'tests').iterdir():
    if f.name!='grade.py':
        assert f.read_bytes()==(a/'independent'/f.name).read_bytes()
caps=[ast.literal_eval(re.search(key+r' = np.array\((.+)\)',source)[1]) for key in ('POOLED','WORST')]
names='Amplitude Ratio Field Background Spectrum Uncertainty'.split()
def read(name):
    lines=(a/'final'/(name+'.log')).read_text().splitlines()
    assert len(lines)==17,lines
    assert all(line.startswith(f'panel {ix} ') for ix,line in enumerate(lines[:12],1))
    vals=[list(map(float,l.split()[2:])) for l in lines[:12]]
    d={k:list(map(float,v)) for k,*v in map(str.split,lines[12:])}
    d['raw']=lines[:14]
    d['regimes']=vals
    return d
def violations(x,bounds):
    return [k for k,v,q in zip(names,x,bounds) if v>q]
runs=[f'{suite}-{i}' for suite in ['dev','independent'] for i in [1,2]]
ctrl='nop standalone_bypass decoupled_or_static strong_competent_baseline'.split()
data={k:read(k) for k in runs+ctrl}
for i in [0,2]:assert data[runs[i]]['raw']==data[runs[i+1]]['raw']
for k,d in data.items():
    assert d['reward']==[float(k in runs)]
    assert d['peak'][0]<3*1024**3 and d['elapsed'][0]<120
doc=f"""# Round 0 engineering report

## Scope and critical path

The pinned repository implements a viable offline spectral inverse problem. The journal metadata and the prefetched preprint are distinguished in PROVENANCE.md. This benchmark retains the physical decoder, condition-dependent spectral background and probabilistic amplitude interpretation. It replaces training with a deterministic inverse extension. It makes no claim to replicate in vivo performance or scanner throughput.

The 12 acquisition regimes each have three independent 16×16 patches, totaling 9,216 voxel spectra per run. The forward model uses complex 512-sample multiplets, a co-shifted broad component, field-dependent decay and phase, a conditional natural spline, thermal noise and sparse gross errors. The hidden generator varies anatomy, tissue contrasts, unlabelled foci, sensitivity, noise, shim gradient, phase, broadening, corruption and background structure. Each panel shares a physical setting across its patches while spline complexity changes. All nominal acquisition settings are in tests/phantom.py. Each test is a spatial field inference problem with unknown nuisance and tissue parameters.

The worker calls the edited Engine.predict_ensembles and Encoder_Model on observed arrays. Only those two submission files are copied. The grader validates raw member arrays and computes the physical prediction itself. Its hash-checked core routes both synthesis and submitted estimates through model_decoder, get_model_parameters, lc_met, lc_mm, inputSig and the adapted natural cubic interpolation. Ensemble reduction includes the original weighted population variance code. The solution subclasses this same decoder and uses its basis, grid and condition-specific design in a vectorized differentiable spectral model. No submitted reconstruction or claimed score is trusted. A standalone fitter left beside the starter cannot participate. Private audit.py compared each condition with a direct Fourier matrix, checked ensemble moments, known-truth metrics and invalid parameter rejection. The one public smoke case checks shapes only.

## Inference and discrimination

The reference initializes a shift and phase dictionary search in a projected space. Robust joint Gauss–Newton updates fit concentrations and the nuisance line shape while comparing four spline complexities. A linearized per-voxel covariance couples overlapping resonances, spline ordinates and field parameters. The spatial update combines tissue effects, coil-scaled concentration variation, field trends and locally correlated spline residuals. A block-preconditioned conjugate gradient solve preserves the cross-parameter likelihood. Iterative reweighting feeds spatial estimates back into contamination rejection. The reported variance is a marginal approximation. One ensemble member suffices.

A development run exposed an unstable inverse. The final model regularizes the normal matrix by 1e−7 and symmetrizes its inverse. Early tests also exposed unstable low-reference ratios. Final ratio errors are weighted by true tCr in both the contract and verifier. Dev seed 674291 and an exploratory seed were used for calibration. Seed {num} was drawn after the final thresholds were fixed. Only the seed differs in independent/. No parameter changes between suites.

## Oracle evidence

Headroom is 100 × (1 − error / limit). Worst is the maximum regime mean on each axis. Display values are rounded. Logs in final/ retain full precision. Both consecutive runs on each suite have identical per-regime, pooled and worst score lines.

| Lock | Axis | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for j,lock in enumerate(['pooled','worst']):
    for i,key in enumerate(names):
        cap=caps[j][i]
        row=f'| {lock} | {key} | {cap} |'
        for run in runs[::2]:
            value=data[run][lock][i]
            margin=100*(1-value/cap)
            assert 15<=margin<=24,(lock,key,margin)
            row+=f' {value:.7f} | {margin:.2f}% |'
        doc+=row+'\n'
doc+="""
All four oracle runs satisfy the discrete gates with zero schema, nonfinite, positivity, padding, weight, knot or field-bound violations. Every run completed all 36 patches. These are exact pass/fail tests without a continuous margin.

## Docker runs

Built environment/ with the requested dev tag on the authorized ARM64 image. No extra packages or CUDA allocation. The CPU path fits the limits so the GPU template was omitted. Private run.sh sets two CPUs, the four thread caps, 3 GiB memory, no networking and automatic removal on every run. Numerical kernels use one thread in the worker. Timings below cover the grade.py process from main entry to verdict, including worker startup, synthesis and scoring, excluding container and grader imports. Memory is the container cgroup peak including setup and imports. The Docker runs invoke the installed solution or control and the actual tests/test.sh reward path.

| Run | Reward | Seconds | Peak MiB | 600 s / time | Failed pooled axes | Regimes failing ≥1 / ≥2 axes |
|---|---:|---:|---:|---:|---|---|
"""
for k,d in data.items():
    fail=violations(d['pooled'],caps[0])
    faults=[violations(x,caps[1]) for x in d['regimes']]
    count=sum(bool(x) for x in faults)
    multi=sum(len(x)>=2 for x in faults)
    sec=d['elapsed'][0]
    doc+=f"| {k} | {d['reward'][0]:.1f} | {sec:.3f} | {d['peak'][0]/2**20:.1f} | {600/sec:.1f}× | {', '.join(fail) or 'None'} | {count} / {multi} |\n"
assert multi>=4 and len(fail)>=2
doc+="""
The untouched starter emits nominal constants. The bypass supplies a separate nonlinear spatial fitter without modifying the workspace integration. The decoupled control performs robust spectral fitting, model selection and Fisher uncertainty independently per voxel. The strong control uses the same dictionary search, robust nonlinear update and pooled complexity selection as the reference. It further applies inverse-variance tissue and trend regression, adaptive spatial Gaussian filtering, estimated local high-frequency power, uncertainty propagation and three rounds of residual feedback. It honors the bounds and interfaces. Its marginal spatial correction loses information carried by correlations among amplitude, linewidth and background errors.

### Strong control by regime

| Regime | Amplitude | Ratio | Field | Background | Spectrum | Uncertainty | Failed ceilings |
|---|---:|---:|---:|---:|---:|---:|---|
"""
for i,(x,y) in enumerate(zip(d['regimes'],faults),1):
    doc+=f'| {i} | '+ ' | '.join(f'{v:.7f}' for v in x)+' | '+(', '.join(y) or 'None')+' |\n'
doc+=f"""
A-STATUS counts the {multi} regimes failing at least two ceilings. The number with any breach is {count}. The controls demonstrate discrimination against these implementations. No live frontier-agent trial was run.

## Contract audit

The fixed crop, sample clock, coordinate origin, row order, nonperiodic patch support, FFT normalization and signs, line-shape units, spline boundary and evaluation grid, member order, positive reference, gain convention and uncertainty scale are explicit. There are no temporal causality windows, ranking ties or hidden rounding decisions. Equal weights and repeated conditions are permitted. Patch, regime and suite aggregation have separate definitions. Public file checks and hashes are in PUBLIC-HANDOFF.md.
"""
(a/'A-REPORT.md').write_text(doc)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['7 T complex time-domain multiplet and macromolecule decoding','joint field, phase and decay inference','conditional spline background separation','tissue-aware spatial quantification and amplitude uncertainty'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(doc[doc.index('| Lock'):doc.index('The untouched')])
