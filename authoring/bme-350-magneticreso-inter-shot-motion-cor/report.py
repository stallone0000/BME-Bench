from pathlib import Path
import json
pools = [.0081,.176,.310,.0048,.00596]
local = [.01055,.190,.336,.00545,.00710]
axes = ["Image pair","Perfusion","Perfusion edges","Clean encoding","Motion RMS"]
def load(name):
    return Path("evidence",name+".log").read_text().strip().splitlines()
def row(name,i):
    return list(map(float,load(name)[i].split()[1:]))
def table(values):
    return ' | '.join(f'{n:.9g}' for n in values)
names = ['dev1','dev2','fresh1','fresh2']
for name in names:
    assert load(name)[-2]=='1.0'
    assert float(load(name)[-3].split()[1])<=120 and int(load(name)[-1])<3*2**30
    assert load(name+'')[:14] == load(name[:-1]+'1')[:14]
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for name in controls:
    assert load(name)[-2]=='0.0'
report = """# Round 0 engineering report

## Fit and actual execution

The pinned MIT source has a complete multicoil imaging engine. See PROVENANCE.md for section and source mapping. No prior B or C report existed. The task uses the repository's actual centered FFT, sampling, sensitivity and motion operators. The starter has the original trilinear bug. It interchanges the x and z extents and strides, and discards partial boundary cells. The oracle repairs all three issues in place and extends ASL in the existing package. The grader checks the three immutable core files by SHA-256, exercises the pull on three complex fields including a noncubic identity, and checks the physical prediction on every scan against a separate SciPy grid-constant interpolator and unitary FFT. The only solver measurement is the upstream SenseOP.adj result. Both re-encoded contrasts use MotionCompensatedSenseOP.fwd. The fixed entry point and original broken sparse operator make an unintegrated program fail even before clinical quality scoring.

Each scan is one tag/control pair, with eight receive channels and eight shots. The phantom has a spatially varying cortex, deep tissue, ventricles, partial volume, local perfusion excursions, complex sensitivities, additive thermal noise and unknown scanner phase ramps. Six motion families (ramp, step, oscillation, alternation, transient and irregular sweep) are each used twice under different acquisition and noise conditions. Both R=4 lattices and both loop orders occur. tests/phantom.py defines the 12 profiles. The first acquisition anchors all degrees of freedom. Reduced resolution, supplied sensitivity maps, trilinear sampling, phase-referenced real images and the added phase gradients are engineering choices for this benchmark. It does not estimate clinical blood flow or reproduce the in vivo study.

## Inference and discrimination

The oracle exploits the periodic Fourier mask PSF to form sparse coil normal matrices. Regularized shot inversion yields complex navigators. Registration estimates six rigid coordinates and four phase parameters at two resolutions, allowing transient contrast gain. A joint linearization updates the common anatomy, half difference and seven free scanner states. Active support is refined after an initial expansion. Each scan supplies its own contrast regression over estimated intensity, tissue depth and position. Marginalizing its coefficients leaves a spatial penalty with a low-rank correction. Column-scaled CG solves the coupled system. No seed or profile identifiers enter the solver.

Early calibration found that an alternating inverse with a constant contrast ratio matched the initial reference. We increased the variation in alias conditioning, improved support inference for both solvers, and developed the adaptive tissue model above. The final strong control shares the exact PSF blocks, navigator registration, sparse geometry, support expansion and scanner phase model. It alternates four regularized two-contrast inversions with up to four Gauss-Newton steps per free shot per update. The contrast prior penalizes departures from a proportional difference and their spatial gradients. It achieves good structural fidelity and encoding consistency while missing tissue-specific perfusion. No agent trial was run. These are mechanical controls, not a measured frontier-model failure rate.

## Oracle results

The 48 development scans use seeds 4392, 2465, 59192 and 109062 crossed with the profiles. After freezing the solver and limits, an independent 48 scans used 895412, 360741, 231904 and 673213 with the same physical profile definitions. Only the verifier seed list changes. The paired runs match exactly on all 12 five-dimensional regime rows, pooled means and maxima. The margin is 100 × (limit − error) / limit. The regime row shows the largest of the 12 means on that axis. All displayed numbers are rounded. Full precision is in evidence/.

| Axis | Lock | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for i in range(5):
    for k,label,limit in [(12,'pooled',pools[i]),(13,'worst',local[i])]:
        d,f = row('dev1',k)[i],row('fresh1',k)[i]
        m,n = [100*(1-v/limit) for v in [d,f]]
        print(axes[i],label,round(m,2),round(n,2))
        assert 15<=m<=24 and 15<=n<=24
        report += f'| {axes[i]} | {label} | {limit} | {d:.8g} | {m:.2f}% | {f:.8g} | {n:.2f}% |\n'
report += """
Discrete locks have zero tolerance for failed cases. Each run passed 3/3 sparse pull probes, 48/48 shape, finite, range and anchor checks and 48/48 independent encoding checks. Both suites passed 5/5 pooled and 60/60 local inequalities. No timing score is used.

| Run | Reward | Verifier seconds | 600 s / time | Cgroup peak MiB |
|---|---:|---:|---:|---:|
"""
for name in names:
    data = load(name)
    sec = float(data[-3].split()[1])
    report += f'| {name} | {data[-2]} | {sec:.3f} | {600/sec:.2f}× | {int(data[-1])/2**20:.2f} |\n'
report += """
## Development controls

| Control | Reward | Pair | Perfusion | Edges | Encoding | Motion | Regimes failing |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for name in controls[:2]:
    report += f'| {name} | 0.0 | — | — | — | — | — | pull failed first |\n'
for name in controls[2:]:
    failed = [sum(x>y for x,y in zip(row(name,j),local)) for j in range(12)]
    report += f'| {name} | 0.0 | {table(row(name,12))} | {sum(v>0 for v in failed)}/12 |\n'
assert min(failed)>=2
report += """
The first two controls fail the identity pull. The bypass supplies an independent Fourier/coil-combination program outside the required path. The static control repairs the matrix and combines all shots by contrast with zero motion and drift. The strong control exceeds both perfusion limits in every regime and fails three pooled limits. Its per-regime measurements follow.

| Profile | Pair | Perfusion | Edges | Encoding | Motion |
|---|---:|---:|---:|---:|---:|
"""
for j in range(12):
    report += f'| {j} | {table(row(name,j))} |\n'
report += """
## Reproduction and scope

Harbor 0.28.0 parsed the task with two CPUs, 4096 MB, 8192 MB storage, no GPU and the in-container verifier. Validation used the prescribed dev tag built from environment/ and clean offline Docker containers with a stricter 3 GiB cgroup limit including swap, two CPUs and the four thread limits. The image retains root. Candidate Python runs separately without privileges. The verifier reads only arrays from that process. The reference and verifier are outside the image context. One interface fixture was exercised before and after repair. No full Harbor agent job was launched.

After rebuilding the specified tag, run ./validate dev1 dev2 fresh1 fresh2 and ./validate nop standalone_bypass decoupled_or_static strong_competent_baseline from this directory. The run wrapper uses --rm and a distinct sql- container name. See evidence/ for the captured logs, audit for the public-file check and PUBLIC-HANDOFF.md for hashes.
"""
Path('A-REPORT.md').write_text(report)
s=json.loads(Path('seed_spec.json').read_text())
status={k:s[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=s['head_sha'],
              real_system_mechanisms=['segmented multi-coil 3D Fourier encoding','six-DOF inter-shot self-navigation','scanner phase estimation','motion-compensated tag/control perfusion inversion'],
              wrong_controls_failed=4,strong_baseline_failed_regimes=sum(x>=2 for x in failed))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
