from check import *
import hashlib
seed=json.loads(Path('seed_spec.json').read_text())
root=Path('../../tasks')/seed['task_id']
def public():
    files=[root/'instruction.md', root/'task.toml', *sorted((root/'environment').rglob('*'))]
    manifest='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(root)) for p in files if p.is_file())
    Path('PUBLIC-HANDOFF.md').write_text('''# Public handoff

The public surface consists of the files below. SHA-256 paths are relative to the task root. The network parameters contain only float32 values, with no archive, paths or serialized model metadata. A recursive case-insensitive scan including binary files across the whole task found zero provenance or anonymity leaks. No patient data, public hidden fixture, upstream identifier or citation is included. The public smoke checks one 16³ interface example.

```text
'''+manifest+'\n```\n')
public()
names=['dev1','dev2','fresh1','fresh2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def facts(name):
    txt=Path('logs/'+name+'.log').read_text()
    m=re.search(r'wall=(\d+) peak=(\d+) reward=([\d.]+)',txt)
    wall,peak,reward=map(float,m.groups())
    assert reward==float(name in names[:4])
    return wall,peak/2**20,reward
stats=[facts(n) for n in names]
for x,y in [('dev1','dev2'),('fresh1','fresh2')]:
    for key in ('pooled','regimes','safety','passed'):
        assert read(x)[key]==read(y)[key]
s=read('strong_competent_baseline')
bad=np.array(s['regimes'])>LIMIT
count=int((bad.sum(1)>=2).sum())
assert count>=4 and (np.array(s['pooled'])>POOLED).sum()>=2
labels=['Normal mm','Tubular mm','Shell mm','Lung error','Lesion distortion','Bending']
def fmt(row):
    return ' | '.join(f'{x:.7g}' for x in row)
def table(a,b,c):
    text='| Axis | Limit | Development | Margin | Independent | Margin |\n|---|---:|---:|---:|---:|---:|\n'
    for label,x,y,z in zip(labels,a,b,c):
        text+=f'| {label} | {z:.7g} | {x:.7g} | {100*(1-x/z):.2f}% | {y:.7g} | {100*(1-y/z):.2f}% |\n'
    return text
d,h=read('dev1'),read('fresh1')
P,Q=np.array(d['pooled']),np.array(h['pooled'])
W,X=[np.max(v['regimes'],axis=0) for v in (d,h)]
assert np.all((np.array([P,Q])/POOLED>=.76)&(np.array([P,Q])/POOLED<=.85))
report='''# Role A validation

## System and grounding

Stage 0 passed. The pinned code includes a five-level gated encoder, skip decoder, flow head, transform layers and a 4 MiB model. The offline CPU route on the authorized ARM64 image is sufficient. No GPU slot, extra installation, training, patient files or external model is needed. The manuscript, commit, cited edition, exact source ranges and adaptations are in PROVENANCE.md.

The trusted verifier runs two recurrent steps on each pair from the frozen network prefix with original learned kernels. Each step conditions on the two masks and two CT channels, propagates encoder states and resamples the original moving observations. A separate process executes the submitted Registration.refine inside networks.py. Only two raw residual velocity fields return to the scoring process. It checks type/shape and values across this boundary, integrates both signs and composes on top of its own initial fields using the vendored VecInt and SpatialTransformer. Upstream Jacobian code acts on the result in both directions. Changing frozen code, leaving networks.py untouched or writing an independent script cannot produce a passing registration. The worker shares the container and the service assumes compliance with the interface.

Each suite draws 24 32³ pairs. In order, dominant stresses include shift, stretch, torsion, diaphragm excursion, noise, reduced contrast, high gain with clipping, streak, mixed artifact, bulky mass, mediastinal involvement and combined motion/scan shift. Each profile couples multiple effects. The hidden coordinate map and healthy fields give dense truth despite unpaired lesions. Anisotropic mass shapes and positions, texture, noise, organ dimensions, offsets and motion phases vary with seed. The metric split exposes the trade between local rigidity, adjacent localization, vascular and lung alignment and healthy smoothness. These results apply only to synthetic volumes.

The oracle fits a multiscale symmetric intensity model and spatial bias with low-frequency deformations and curvature regularization. It estimates local rigid translations on both supports, factors the residual against the frozen reverse estimate, corrects composition error and projects reverse drift in moving coordinates. No ground truth or seed access is used. The smoke exercises one shape only. The audit covered static pair order, physical units, grid conventions, interpolation, mask ties, differences, aggregation, direct comparisons and safety on the outer boundary.

## Mechanical runs

The authorized dev tag bmebench-a-bme-259-medicalphysi-tumor-aware-recurrent:dev was built from environment. The installed Harbor TaskConfig accepted the TOML. Both starter and oracle passed smoke. All 34 parameter tensors matched the original checkpoint by name and value. The private run.sh records exact CPU, thread, memory and network flags. Test runs used fresh disposable containers and the same tests/test.sh entry point as Harbor. The private stress.py substitutes only the two seeds (4928671 and 8190257 in place of 221 and 333). These are independent realizations of the same twelve profiles. Raw measurements are in logs/. Both repeat pairs matched exactly on all metrics and safety values.

| Run | Wall s | Peak MiB | Reward |
|---|---:|---:|---:|
'''
for name,(wall,peak,reward) in zip(names,stats):
    report+=f'| {name} | {wall:.0f} | {peak:.2f} | {reward:.1f} |\n'
worst=max(t[0] for t in stats[:4])
report+=f'''
Peak is the cgroup memory.peak reading including the worker. GPU use was zero. The 600 s budget gives {600/worst:.2f}× the slowest clean wall time under shared host load. Wall time is measured around the entire test shell in whole seconds. The verifier uses no speed score.

## Pooled binding axes

Margin is 100 × (limit − observation) / limit. Percentages are computed before display rounding.

'''+table(P,Q,POOLED)+'''
## Worst regime means

Each cell uses the maximum over regimes for that column, regardless of which regime produced it. Four worst-case axes stay in the target band on both suites. The independent lung and lesion maxima have margins of 24.52% and 26.49%. Both remain below 28%. Limits were fixed before drawing the independent cases and were left unchanged.

'''+table(W,X,LIMIT)+'''
## Individual invariants

| Suite | Minimum det | Maximum det | Lowest Dice | Highest native distortion | Failing pairs |
|---|---:|---:|---:|---:|---:|
'''
for name in ('dev1','fresh1','decoupled_or_static','strong_competent_baseline'):
    lo,hi,dice,r=np.array(read(name)['safety']).T
    n=int(((lo<.15)|(hi>3.2)|(dice<.8)|(r>.045)).sum())
    report+=f'| {name} | {lo.min():.6f} | {hi.max():.6f} | {dice.min():.6f} | {r.max():.6f} | {n} |\n'
report+='''
Both oracle suites had zero folds, zero invalid velocity pairs and zero failed regimes. These safety gates use absolute bounds (determinants 0.15 to 3.2, Dice at least 0.80 and single native distortion at most 0.045), separate from the six optimized axes.

## Controls

The nop leaves the workspace untouched. The standalone control supplies a Fourier phase-correlation estimator outside the network. Both hit the integration gate before scoring. The static control uses thoracic tissue centroids after lesion exclusion with approximate warm-start cancellation. The strong control uses three joint forward/reverse multiresolution robust optimizations with an interpolated control lattice, masked smoothing, intensity normalization, membrane and bending costs, extra regularization in affected tissue, soft rigid projection, numerical velocity correction and a second composition residual.

| Pooled control | Normal | Tubular | Shell | Lung | Distortion | Bending |
|---|---:|---:|---:|---:|---:|---:|
'''
for name in names[-2:]:
    report+=f'| {name} | '+fmt(read(name)['pooled'])+' |\n'
report+=f'''
The strong control failed {int((np.array(s['pooled'])>POOLED).sum())} pooled axes and {int(bad.any(1).sum())} regimes. In {count} regimes it exceeded at least two distinct per-regime limits simultaneously, before any individual invariant.

| Regime | Strong control errors over the cap |
|---|---|
'''
for i,m in enumerate(bad):
    report+=f"| {i+1} | "+', '.join(l for l,bad_axis in zip(labels,m) if bad_axis)+' |\n'
Path('A-REPORT.md').write_text(report)
assert worst<=120 and max(t[1] for t in stats)<3072
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['mask-conditioned recurrent 3D CT registration','bidirectional velocity integration and composition','native lesion rigidity and Jacobian safety','healthy-tissue deformation and alignment'],wrong_controls_failed=4,strong_baseline_failed_regimes=count,strong_baseline_any_axis_failed_regimes=int(bad.any(1).sum()))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
