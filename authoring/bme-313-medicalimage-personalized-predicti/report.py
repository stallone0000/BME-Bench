import json,re,ast
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
g=(t/'tests/grade.py').read_text()
def limits(name):
    return ast.literal_eval(re.search(r'^'+name+r' = np.array\((.*)\)',g,re.M)[1])
pool=limits('POOL')
worst=limits('WORST')
def read(name):
    return (a/'logs'/name).read_text()
def fields(s,name):
    return next(x.split()[1:] for x in s.splitlines() if x.startswith(name+' '))
def nums(s,name):
    return list(map(float,fields(s,name)))
def groups(s):
    return [list(map(float,line.split()[2:7])) for line in s.splitlines() if line.startswith('Group ')]
def reward(s):
    return float(re.search(r'^reward=(.*)',s,re.M)[1])
def mb(s):
    return int(re.search(r'^bytes=(.*)',s,re.M)[1])/2**20
labels=['Spread balance','Origin (mm)','Early density','Visibility','Infiltration']
runs=['dev1','dev2','hold1','hold2']
oracle=list(map(read,runs))
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
bad=list(map(read,controls))
assert all(reward(s)==1. for s in oracle)
assert all(reward(s)==0. for s in bad)
for s,r in zip(oracle[::2],oracle[1::2]):
    assert s.split('Seconds')[0]==r.split('Seconds')[0]
assert fields(oracle[0],'Prediction')!=fields(oracle[2],'Prediction')
assert max(mb(s) for s in oracle+bad)<3072
assert max(nums(s,'Seconds')[0] for s in oracle)<120
out=[]
p=out.append
p("""# Role A verification

## Scope and implementation

The seed assigns T06_CPS to a neuro-oncology inverse problem. The physics task reproduces a single-scan inference setting and its normalized-time grid forecasts. There are no clinical recommendations, private scans or claims of reproducing patient outcomes. The upstream neural training experiment exceeds the runtime budget. CPU inference uses the paper's finite-difference prediction path. See PROVENANCE.md for the source audit.

The workspace preserves the 3D product-rule residual, Gaussian initial condition and the segmentation and metabolic data terms from the official code with a NumPy backend. The solver extends PDE and Losses in place. For each face, the unit-increment Laplacian contributes the center coefficient and the gradient correction adds the difference between face and center coefficients. Their sum gives the conservative face conductance. PDE.pde3d generates all six coefficients for the compiled stepping loop. PDE.ic supplies every initial field. The two original segmentation losses select a starting scale among nine tissue-specific evolutions. The joint fit then uses the original smooth visibility function alongside a new censored scanner residual. It infers 17 quantities including source, integrated kinetics, cutoffs, translation, spatial gain, offset and nonlinear uptake suppression. The reference uses scaled damped Gauss–Newton with a block Jacobian. All seeds belong to the generator.

The worker receives only shuffled measured volumes and metadata. Prefix hashes, per-subject method observation and separate float64 sparse replay protect the integration path. Call monitoring checks invocations, not semantic data flow against a malicious submission. Review any suspicious no-op calls. A separate process computes scores from the replay. Frozen code and all four methods are required. For each submitted vector the verifier checks the full 13,005 density values. Shared flux cancels between adjacent cells, no edge crosses the box, and the maximum outgoing diffusion plus growth bound is (6×19/6.25 + 14)/40 < 1.

## Experiments

Each seed generates 12 groups of 24 stratified phantoms. The groups cover mild blur, enlarged cavities, strong central voids, resolution loss with displacement, high-contrast tissue with missing planes, large brains with severe voids, strong motion across tracts, ventricular expansion with dropout, small brains with broad blur, high gain gradient under motion, deep suppression with gain variation and a combined severe regime. Tissue morphology, growth, motion direction, cutoffs, calibration and correlated fields are redrawn. The 1% endpoint measures synthetic extent only.

The pooled limits were fixed using development seed 313 before evaluating independently generated seed 41369021. The latter changes all subject draws under the same regime families. Both passed on first comparison. Two secondary group ceilings were tightened after that comparison, early density from 0.0289 to 0.02755 and infiltration from 0.0057 to 0.00565. No solver or pooled limits changed. The private stress launcher changes only the seed and file locations. Final runs below use fresh containers from the final image. Exact inputs, outputs and comparisons can be regenerated with run and check in this directory after rebuilding the image. Commands use Docker with network disabled, 2 CPU quota, 3 GiB cgroup cap, no GPU and the four requested thread limits.

| Run | Reward | Seconds | 600 s factor | Peak MiB | Max replay deviation | Prediction SHA-256 |
|---|---:|---:|---:|---:|---:|---|""")
for name,s in zip(runs,oracle):
    secs=nums(s,'Seconds')[0]
    p(f"| {name} | {reward(s)} | {secs:.3f} | {600/secs:.1f}× | {mb(s):.1f} | {fields(s,'Largest')[-1]} | {fields(s,'Prediction')[-1]} |")
p("""
Timing includes generation, worker compilation, calibration, transport, replay and grading. Peak comes from memory.peak for the container. The four discrete gates (module integration, parameter validity, physical density bounds, replay) passed on every subject in every oracle run. There is no time-based quality component. Logs/audit (lowercase directory) checks the smoke interface, true mask supports, nonzero early norms and zero errors at truth.

## Dual lock

Headroom is 100 × (1 − error/ceiling). For the group lock, the binding margin is the smallest of the five worst-group margins in that suite. Each component is also reported separately.

| Comparison | Cap | Dev | Margin | Holdout | Margin |
|---|---:|---:|---:|---:|---:|""")
for label,lim in [('Pooled',pool),('Worst',worst)]:
    for name,c,d,h in zip(labels,lim,nums(oracle[0],label),nums(oracle[2],label)):
        p(f'| {label} {name} | {c} | {d:.9f} | {100*(1-d/c):.2f}% | {h:.9f} | {100*(1-h/c):.2f}% |')
        if label=='Pooled':
            assert .15<=1-d/c<=.24 and .15<=1-h/c<=.24
        else:
            assert .15<=1-d/c<=.28 and .15<=1-h/c<=.28
p("""
## Controls

All four controls live under a-controls. The standalone implementation runs a working copy in a separate directory and leaves the actual entry points untouched. The static control fits the source centroid and selects among nine complete 3D simulations using both segmentation losses with fixed visibility and no joint scanner correction. The strong control has the full conservative evolution and jointly estimates 16 unknowns. It adds two starts and a pseudo-Huber tracer objective, models affine gain, censoring, background, blur, translation and central depletion with a common fourth-power fractional attenuation. It can fit the attenuation strength per patient. Subject variation in attenuation shape confounds the spread estimate.

| Control | Reward | Five pooled losses in contract order | Groups exceeding ≥2 limits | Peak MiB |
|---|---:|---|---:|---:|""")
for name,s in zip(controls,bad):
    if 'Pooled ' in s:
        vals=', '.join(f'{x:.9f}' for x in nums(s,'Pooled'))
        count=sum(sum(x>c for x,c in zip(row,worst))>=2 for row in groups(s))
    else:
        assert 'NotImplementedError: Patient calibration required' in s
        vals='Starter infer unresolved'
        count='n/a'
    p(f'| {name} | {reward(s)} | {vals} | {count} | {mb(s):.1f} |')
assert count>=4
p("""
| Strong control group | Spread | Origin | Early | Visibility | Extent | Misses |
|---|---:|---:|---:|---:|---:|---:|""")
for i,row in enumerate(groups(bad[-1])):
    p('| '+str(i+1)+' | '+' | '.join(f'{x:.8f}' for x in row)+' | '+str(sum(x>c for x,c in zip(row,worst)))+' |')
p("""
Raw final logs under logs/ retain all group values and process results. This measures the named controls only. Blind frontier-agent performance remains untested.
""")
(a/'A-REPORT.md').write_text('\n'.join(out).replace('Logs/audit (lowercase directory)','logs/audit'))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['3D tissue-weighted conservative reaction-diffusion with no-flux boundaries','Multimodal single-scan inverse calibration with censored tracer and unknown motion','Normalized-time replay and low-density infiltration contours'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
