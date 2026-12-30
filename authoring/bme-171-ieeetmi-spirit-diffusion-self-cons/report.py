from pathlib import Path
import json
import tomllib,hashlib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
s=json.loads((a/'seed_spec.json').read_text())
def load(key):
    lines=(a/f'logs/{key}.log').read_text().splitlines()
    r=json.loads(lines[-3].removeprefix('REPORT '))
    assert float(lines[-2])==r['reward']
    r.update(peak=int(lines[-1]))
    return r
names=['oracle_dev1','oracle_dev2','oracle_fresh1','oracle_fresh2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
rows=list(map(load,names))
mean=[.0668,.219,.260,.00640,.0359]
worst=[.0803,.254,.326,.00815,.0560]
metrics=['Foreground','Missing spectrum','Wall detail','Phase quadrature','Acquisition']
for r in rows[:4]:
    assert r['reward']==1 and r['seconds']<=120 and not any(r['failed'])
    for label,limits in [('mean',mean),('worst',worst)]:
        assert all(.15<=1-x/b<=.24 for x,b in zip(r[label],limits))
for r in rows[4:]:
    assert r['reward']==0
for i in (0,2):
    assert rows[i]['scores']==rows[i+1]['scores']
    assert rows[i]['digest']==rows[i+1]['digest']
assert rows[0]['digest']!=rows[2]['digest'] and rows[4]['digest']==rows[5]['digest']
assert all(r['peak']<3*1024**3 for r in rows)
nfail=sum(v>=2 for v in rows[-1]['failed'])
assert nfail>=4
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
for x in (t/'tests').iterdir():
    assert x.read_bytes().replace(b'SEED = 17111\n',b'SEED = 93742811\n')==(a/'fresh'/x.name).read_bytes()
def vector(x):
    return ' | '.join(f'{v:.7f}' for v in x)
text="""# Round 0 engineering report

## Scope and fit

The benchmark exercises a deterministic reverse-time solver for multi-channel accelerated MRI. The offline path is the public repository's calibrated coil physics and discrete probability-flow branch. The specified imaging base runs the small NumPy/SciPy kernels on ARM64 CPU without GPU reservation, weights, training, network, proprietary libraries or clinical records. See PROVENANCE.md for the citation and mapping. The evaluation concerns reconstruction fidelity in simulation. It makes no clinical performance claim.

Each of 12 acquisition profiles has eight separately seeded planes. The generator integrates a subpixel phantom with ventricular boundaries, tissue compartments, suppressed lumens, eccentric wall thickening and finite resolution. Six or eight compressed receivers have different complex spatial responses. The object phase varies spatially. The prescan has smooth relative amplitude and phase errors. A fully observed reference square anchors undersampled variable-density phase encodes acquired in segments with uncertain translations and phase. The forward simulation adds independent thermal noise to each quadrature. Two-dimensional phase-encoding masks model data after readout inversion.

The profiles in tests/phantom.py combine contrast, receiver diversity, map mismatch, noise, motion-monitor uncertainty, phase curvature, mask anisotropy and wall width. The score simultaneously penalizes intensity error, unsupported spectral error, wall gradient error, quadrature leakage and re-encoding disagreement. The last axis competes with denoising and phase fidelity. Pooled error and the worst of the 12 regime means must both pass. All 96 planes must finish the interlocked calibration and 56 updates.

## Execution evidence

* src/calibrate.py includes upstream valid-window construction, complex normal equations, per-coil center exclusion, ridge fits, forward, adjoint and image-domain normal. utils.py includes the centered unitary transform pair and the complex receiver projector. sde_lib.py runs the discretized reverse drift and twice-projected conditioning. Only the two marked extension regions are editable. tests/grade.py verifies the fixed code digests and stages only these modules and utils.py. A separate numerical process receives one acquisition at a time and transfers raw arrays. The parent evaluates against private truth without importing candidate code. This is interface isolation, not a security boundary against a malicious root user.
* operators.py compared the calibrated symbol to an explicit sum of shifted multi-coil data (relative error 4.77e-16). The adjoint identity error was 6.78e-15, the normal error 6.15e-16 and the projector idempotence error 2.09e-16. Removing the normal in a separate diagnostic changed the reference coil image by 1.24% in relative norm, and the starter by 20.85%. See logs/operators.log and logs/op_ref.log.
* The reference fits smooth complex field corrections with circular phase updates, order-dependent regularization and finite ACS support correction. It initializes shot parameters with a bounded joint projected-energy fit and updates them from the current spectrum using per-shot normal matrices. The analytic score uses a positive latent image, finite-resolution blur, reweighted gradient shrinkage with warm-started dual variables, momentum and quadrature correction. The fixed reverse operator supplies calibrated drift, map projection and measured-data feedback. The result is the final multi-coil iterate. The oracle never sees latent anatomy or true poses.
* The single public smoke checks signatures and types. Both starter and reference passed it. Running solve.sh twice on the same workspace gave the same two file hashes. The contract fixes coordinates, Fourier sign, scale, boundaries, ramp sign, reference row, call order, denominator masks, difference origins, averaging and inclusive comparisons. No causal clock, temporal interpolation or ranking applies.

## Calibration and reproducibility

The first additional calibration seed 620319 exposed a 9.52% worst-phase margin against the provisional 0.008 limit. Increased regularization of high spatial orders brought its worst phase error from 0.00723841 to 0.00660231. After calibrating, the held-out run used new seed 93742811. Only the seed changes in fresh/grade.py. All final runs used the same locked source and limits. The table reports unrounded comparisons with displayed values rounded for reading. Headroom is 100 × (limit − measured error) / limit. Worst means the largest profile mean on that axis.

| Lock | Error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for label,limits in [('mean',mean),('worst',worst)]:
    for i,b in enumerate(limits):
        x,y=rows[0][label][i],rows[2][label][i]
        text+=f'| {label} | {metrics[i]} | {b} | {x:.8f} | {100*(1-x/b):.2f}% | {y:.8f} | {100*(1-y/b):.2f}% |\n'
text+="""
Hard checks are pass/fail. Each reference run passed 96/96 map normalizations, all 5,376 finite score and bounded pose checks, 5,376 finite amplitude-limited state checks, the exact zero reference row throughout and all 60 regime inequalities. There is no tolerance-based partial reward for these invariants.

| Run | Seed | Reward | Seconds | Peak MiB | Output SHA-256 prefix |
|---|---:|---:|---:|---:|---|
"""
for key,r in zip(names,rows):
    text+=f"| {key} | {r['seed']} | {r['reward']} | {r['seconds']} | {r['peak']/2**20:.2f} | {r['digest'][:16]} |\n"
slow=max(r['seconds'] for r in rows[:4])
text+=f"""
Full output SHA-256 values and every regime error match within each pair of runs. See logs/<run>.log for raw values and cgroup memory. The slowest oracle took {slow:.3f} s, giving {600/slow:.2f}× at the Harbor timeout and {570/slow:.2f}× at the inner guard. GPU allocation was zero. Peak is cgroup memory.peak measured in each disposable container after verification. The largest observed peak over all eight runs was {max(r['peak'] for r in rows)/2**20:.2f} MiB.

## Negative controls

The nop ran the starter. The standalone control installed a working sensitivity-encoded CG solver outside the integration points and exercised it on the smoke data. Its hidden outputs were bit-identical to the starter. The static solver used ACS ratio maps, fixed monitor poses and scale-dependent quadratic shrinkage. The strong solver used smoothed prescan-relative receiver fits, a joint bounded L-BFGS fit for all segment phases and shifts, iterative shot refinement with full 3×3 systems, and accelerated complex TV with eight dual iterations per step and a noise-dependent schedule. It completed the entire numerical protocol and improved the pooled measurement fit over the reference. It failed four pooled axes, at least one ceiling in all 12 regimes and two or more ceilings in {nfail} regimes.

| Control | Foreground | Spectrum | Wall | Phase | Acquisition | Failed pooled axes | Regimes failing ≥2 | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for key,r in zip(names[4:],rows[4:]):
    text+=f"| {key} | {vector(r['mean'])} | {sum(x>b for x,b in zip(r['mean'],mean))} | {sum(v>=2 for v in r['failed'])} | {r['reward']} |\n"
text+="""
### Strong control by regime

| Profile | Foreground | Spectrum | Wall | Phase | Acquisition | Failed ceilings |
|---|---:|---:|---:|---:|---:|---|
"""
for i,score in enumerate(rows[-1]['scores']):
    text+=f"| {i} | {vector(score)} | {', '.join(m for m,x,b in zip(metrics,score,worst) if x>b)} |\n"
text+="""
## Reproduction

Build the environment with network disabled and the authorized development tag. From this authoring directory run ./run.sh with any run name in the timing table. The wrapper applies --rm, --network none, two CPUs, a 2800 MiB cgroup cap, read-only solution/control and test mounts, and the actual tests/test.sh entry point. The dev image is disposable. No Harbor model trial was used as evidence. These controls measure discrimination against the implemented solvers and cannot guarantee a particular agent outcome.
"""
(a/'A-REPORT.md').write_text(text)
status=dict(status='ready_for_b',task_id=a.name,subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['ACS multicoil kernel calibration and normal operator','projected conditional reverse diffusion','segmented Fourier encoding and joint phase and displacement estimation','complex vessel-wall reconstruction and data fidelity'],wrong_controls_failed=4,strong_baseline_failed_regimes=nfail)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
