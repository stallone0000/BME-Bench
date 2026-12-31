"""Recompute the summary from final verifier transcripts."""
from pathlib import Path
import json, re
seed=json.loads(Path('seed_spec.json').read_text())
task=Path('../../tasks')/seed['task_id']
src=(task/'tests/grade.py').read_text()
import ast
limits=[ast.literal_eval(re.search(key+r' = np.array\((.*)\)',src)[1]) for key in ['POOLED','WORST']]
axes=['Complex','Readout','Projection','Deficit','Residual']
def read(name):
    rows=(Path('logs')/name).read_text().splitlines()
    assert len(rows)==18, name
    nums=[json.loads(row[row.index('['):]) for row in rows[:14]]
    return nums,float(rows[15]),int(rows[16].split()[1]),int(rows[17].split()[1])
oracle=['dev1','dev2','fresh1','fresh2']
ctrl=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs={k:read(k) for k in oracle+ctrl}
for k in ('dev','fresh'):
    assert runs[k+'1'][0]==runs[k+'2'][0]
assert all(v[1]==float(k in oracle) and v[3] <=3*2**30 for k,v in runs.items())
assert max(runs[k][2] for k in oracle)<=120
lines=[]
def add(s):
    lines.append(s)
add("""# Round 0 engineering report

## Scope

The task reconstructs accelerated 3D fluid-sensitive MRI after readout separation. The subject is a small volume with a branching lumen, thin side ducts, fluid reservoirs, spatial phase and heterogeneous background. The scanner has five complex receiver channels, four shots, partial Fourier coverage and an irregular sampling lattice. Each regime has two eight-plane acquisitions. The 12 parameter sets in tests/scans.py change coverage, interleaving, direction and scale of excursions, noise, array localization, object phase, through-plane slope, branch width, signal loss and branching. The physical input is undersampled multi-coil k-space. No truth, patient scan or pretrained network is submitted to a solver function.

Only recon/data/transforms.py and recon/models/resnet.py are editable. The verifier installs a clean package and checks the other numerical sources against its manifest. Its subprocess sees one masked acquisition per call. The parent uses the original split sampler, centered transforms, sensitivity expansion and reduction, batched differentiable normal-equation solver and relative complex loss. A solver that writes an independent image cannot replace the reported image. The process separation limits inadvertent leakage. It does not provide an adversarial security sandbox against a root agent.

The first extension recovers common shot motion and phase. The second supplies three frozen image estimates to the scan-specific regularizer. Two fitting partitions, one validation partition and a final full acquisition are cached independently. The fitted channel weights and positive consistency penalty are selected by validation. This is a reduced trainable stage with real backpropagation through CG. See PROVENANCE.md for deviations from the full research network. The model approximates motion by coil-image phase ramps and uses an exact simulated reference, so the limits are engineering criteria without clinical validation.

## Evidence

The private audit in lab/audit.py verified disjoint masks and complete coverage on all 48 acquisitions. A numerical probe comparing the original torch forward operator with the independent SciPy implementation had relative error 1.48e-7. The adjoint inner product error was 1.42e-8. Regimes 1, 6 and 9 each executed 14 stage calls. Selected penalties changed from 0.18268 to 0.41133, 0.48624 and 0.29056 respectively. The selected first channel weights were 0.13233, 0.10054 and 0.17561, versus an initial 1/3. Both starter and solved interface smokes passed. Raw output is in logs/audit.

The oracle eliminates unknown image coefficients in a noise-regularized coil covariance objective. It fits bounded ramps by frequency continuation, with additional starts for suspect solutions. A single initial scale had failed on regime 6 during development. The spatial prior alternates low-order phase estimation and accelerated positive synthesis with a subvoxel point spread function. A local support estimate varies shrinkage against a smoother tissue component. Different iteration depths give the trainable stage a choice between detail, noise and aliasing. No phantom geometry or test answers are encoded in the solution.

## Reproduction and resource use

Run ./build and ./check oracle dev dev1 from this private directory. Repeat with dev2 as log name. Use ./check oracle 42197 fresh1 and repeat with fresh2. The stress check changes the seed and test directory only. Development uses 1357 and 1358. Independent stress uses 42197 and 42198 after calibration. Earlier diagnostic logs dev0, study1 and tune are intermediate experiments, excluded from this report. The final transcripts for each pair match exactly across all regime and aggregate metric values.

The authorized ARM64 imaging base runs offline without a GPU request. The image tag is bmebench-a-bme-357-magneticreso-zero-shot-self-superv:dev. Docker used two CPUs, a 3 GiB memory and swap ceiling and all four thread variables set to two. Numerical workers use one thread to avoid oversubscription. Times include setup inside the container and are rounded to whole seconds. Peak bytes are from the container cgroup. The 600 s timeout is a safety limit and timing is never scored.

| Run | Reward | Seconds | Peak bytes | Timeout factor |
|---|---:|---:|---:|---:|""")
for k in oracle+ctrl:
    _,reward,t,peak=runs[k]
    add(f'| {k} | {reward:.1f} | {t} | {peak} | {600/t:.1f}× |')
add("""
## Oracle margins

Every axis is an upper limit. Margin equals 100 × (limit − observed) / limit. Each regime mean has the same weight. The second lock tests the largest regime mean for each axis.

| Lock | Axis | Limit | Development | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for lock,caps in enumerate(limits):
    for i,cap in enumerate(caps):
        obs=[runs[k][0][12+lock][i] for k in ('dev1','fresh1')]
        pct=[100*(1-x/cap) for x in obs]
        assert all(15<=x<=24 for x in pct), (lock,i,pct)
        add('| {} | {} | {:.3f} | {:.8f} | {:.2f}% | {:.8f} | {:.2f}% |'.format(['Pooled','Worst'][lock],axes[i],cap,obs[0],pct[0],obs[1],pct[1]))
add("""
Each run passed all 96 feature-pair checks including exact zero anchor, finite arrays, displacement and phase bounds, plus all 24 complex volume checks including the peak magnitude ceiling of 1.6. These are hard validity gates, with no partial credit.

## Controls

Each control ran through the same tests/test.sh in a fresh container. Reproduce with ./check NAME dev NAME. The untouched workspace supplies an adjoint estimate. The standalone control installs and exercises an independent iterative SENSE CLI without changing the two modules. Its output is ignored by design. The static control supplies three regularized 24-step CG solutions without shot adjustment. The strong control shares the full oracle alignment algorithm, uses complex isotropic 3D TV with 90 accelerated iterations, six dual updates per iteration, a soft phase constraint, noise-scaled continuation and three candidate strengths. It participates in the same learned fitting and consistency steps. The per-regime count below requires at least two simultaneous worst-lock violations.

| Control | Complex | Readout | Projection | Deficit | Residual | Pooled failures | ≥2 failures by regime | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
def failures(row,limit):
    return [a for a,x,c in zip(axes,row,limit) if x>c]
for k in ctrl:
    scores,reward,_,_=runs[k]
    pooled=scores[12]
    n=sum(len(failures(row,limits[1]))>=2 for row in scores[:12])
    add('| '+k+' | '+' | '.join(f'{x:.7f}' for x in pooled)+f' | {len(failures(pooled,limits[0]))}/5 | {n}/12 | {reward} |')
assert n>=4 and len(failures(pooled,limits[0]))>=2
add("""
### Strong numerical control by regime

| Regime | Complex | Readout | Projection | Deficit | Residual | Worst-lock failures |
|---|---:|---:|---:|---:|---:|---|""")
for j,row in enumerate(scores[:12]):
    add(f'| {j+1} | '+' | '.join(f'{x:.7f}' for x in row)+' | '+(', '.join(failures(row,limits[1])) or 'None')+' |')
add("""
Unrounded values appear in the individual logs. The controls measure discrimination against these implementations. No frontier agent trial was performed. The anonymity review and public digests are in PUBLIC-HANDOFF.md. Keep the complete original MIT notices with this internal distribution.""")
Path('A-REPORT.md').write_text('\n'.join(lines)+'\n')
status={'status':'ready_for_b',**{k:seed[k] for k in ('task_id','subdomain','stack','repo_url')},'gpu_required':False,'commit_sha':seed['head_sha'],'real_system_mechanisms':['segmented multi-coil Fourier encoding with shot phase and translation','disjoint k-space training and validation masks','cached spatial regularization with scan-specific trainable fusion','differentiable conjugate-gradient data consistency'],'wrong_controls_failed':4,'strong_baseline_failed_regimes':n}
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
