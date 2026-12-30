import json
from pathlib import Path

def rows(name):
    return {a:b for a,*b in (s.split() for s in Path('logs',name+'.log').read_text().splitlines() if s.strip())}
labels=['geometry','flux','porosity','pressure','radial','hoop']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
r=rows('oracle1')
s=rows('strong_competent_baseline')
regimes=['R%02d'%i for i in range(1,13)]
for k in regimes+['mean','max']:
    assert r[k]==rows('oracle2')[k]==rows('audit')[k]
for name in ['oracle1','oracle2']+controls:
    assert rows(name)['reward']==(['0.0'] if name in controls else ['1.0'])
assert all(float(rows(t)['elapsed_s'][0])<=120 for t in ['oracle1','oracle2'])
twice=sum(len(s[k][7:])>=2 for k in regimes)
assert twice>=4
report="""# Round 0 engineering report

## Scope and integration

This CPU-only experiment calibrates a porous arterial wall from 15 asynchronous-in-order steady acquisitions per specimen. Each row contains simultaneous sensor observations. Twelve specimens cover changing thickness and lumen size, compliance, anisotropic strain, two pre-stretch couplings, changes in saturation and hydraulic conductivity, partial sensor dropout, pressure uncertainty, optical drift and coherent frame faults. Loads may reverse in acquisition order. The specimen is always in a steady state. These are controlled phantoms and the score concerns physical predictions. Exact uniqueness of seven continuous coefficients is neither assumed nor graded.

The pinned C++ sources remain central. The private trim.py reproduces the extracted 19 source files including the solver stub. It removes unused model families, formatting and unpopulated automatic differentiation submodule hooks. The original DOF map, state updates, cached profile sampling, two-point element integration, isochoric anisotropy, nonlinear volumetric law, permeability, pressure constraint and moving boundaries all execute in the compiled shared library. The agent restores the nonlinear solver inside that tree and implements the inverse in Python. The fixed bridge independently calls GlobalResidualAssembler on each returned state and samples hydraulic resistance. A separately compiled entry point is unnecessary. A fresh forward process invokes the submitted library after identification. A Python-only fit cannot replace it.

The hidden grader independently forms the strain tensor, constitutive stresses, weak forces, porosity and radial pressure drops in NumPy. Its SciPy reference condenses the radii and flux, in contrast to the full displacement, flux and radii system in C++. Grading computes the exact phantom observations from the independent model, with fixed per-specimen random seeds. It recomputes validation fields at eight exact loads. Evaluation covers 96 states and 3,840 quadrature points. The validation loads include low pressure, the 2 kPa normalization point, physiological inflation and high-pressure extrapolation. The public smoke has only two frames on four elements.

The oracle uses damped finite-difference Newton iterations and a joint bounded inverse over both transverse modes, material properties, latent gauge offsets and shared acquisition drift. It recovers independent pressure sensitivities in grouped sweeps. After robust fitting it tests multi-channel coherence at frame level and refits on retained data. The competing demands are visible in the control results. An optical fit can preserve apparent geometry despite substantially wrong pore pressure, while component-wise robust calibration controls the pressure profile yet misses hoop stress and flux.

## Docker evidence

Run `./gate.sh build oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline` here to repeat the tests. Each trial uses a fresh auto-removed ARM64 container, no network, two CPUs, 2800 MiB combined memory and swap limit, the mounted test tree and only the relevant installation script and files. Image `bmebench-a-bme-121-biomechanics-a-biphasic-modeling-f:dev` was built from the authorized base without downloads. Image digest is recorded in logs/build.log. The image starts as root. The verifier compiles and runs submitted code as an unprivileged child in a temporary tree with read-only inputs. The harness remains root. The raw logs record cgroup memory.peak including compiler and Python processes.

| Trial | Reward | Container peak MiB | Grader seconds | Outcome |
|---|---:|---:|---:|---|
"""
notes=['All limits pass','All limits pass, identical scores','Untouched solver fails at first validation load','Independent Python equilibrium fit returns a material, untouched C++ fails at first validation load','Optical-only fit with static transport and pre-stretch fails all six pooled limits','Full joint robust fit fails five pooled limits']
for name,note in zip(['oracle1','oracle2']+controls,notes):
    a=rows(name)
    mb=int(a['peak_bytes'][0])/2**20
    assert mb<3072
    report+=f"| {name} | {a['reward'][0]} | {mb:.2f} | {a.get('elapsed_s',['early exit'])[0]} | {note} |\n"
report+="""
The slower clean verifier took 40.27 seconds including compilation. The 600 second manifest allows 14.9 times this duration, and even the internal 565 second guard allows 14.0 times. Neither runtime nor resource use is an optimization score. All tests were run through Docker and the packaged shell verifier. No live frontier-agent trial was performed.

## Quantitative gates

Headroom is 100 × (ceiling − error) / ceiling. The alternative denominator using achieved error also stays within the requested band. Values shown are rounded from the raw logs.

| Axis | Oracle mean | Ceiling | Headroom | Oracle maximum | Ceiling | Headroom | Strong mean | Strong maximum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for i,(label,a,b) in enumerate(zip(labels,[.00142,.00750,.00204,.00160,.00483,.067],[.00275,.0145,.00495,.00434,.00950,.098])):
    x=float(r['mean'][i])
    y=float(r['max'][i])
    for val,cap in [(x,a),(y,b)]:
        assert .15<=(1-val/cap)<=.24 and .15<=cap/val-1<=.24
    report+=f"| {label} | {x:.9g} | {a} | {1-x/a:.2%} | {y:.9g} | {b} | {1-y/b:.2%} | {float(s['mean'][i]):.9g} | {float(s['max'][i]):.9g} |\n"
report+="""
## Physical and discrete gates

Hard checks admit zero violations. There is no percentage trade-off against these checks. The separate audit.py run reproduced the score rows exactly and recorded extrema in logs/audit.log.

| Gate | Observed | Required |
|---|---:|---:|
| Valid specimen outputs | 12/12 | 12/12 |
| Coupling recovered, diagnostic only | 12/12 | binary output |
| Valid finite equilibrium states | 96/96 | 96/96 |
| Individual axis checks passed | 72/72 | 72/72 |
| Pooled axis checks passed | 6/6 | 6/6 |
| Peak nodal imbalance, kPa mm | 8.46e−11 | ≤1e−7 |
| Pressure closure, kPa | 3.70e−11 | ≤1e−7 |
| Endpoint mismatch, mm | 5.56e−16 | ≤1e−8 |
| Mid-wall fraction mismatch | 2.61e−15 | ≤1e−7 |
| Relative solid area error | 3.56e−15 | ≤1e−6 |
| Fluid fraction range | 0.3130 to 0.7066 | strictly between zero and one |
| Minimum reference spacing, mm | 0.00460 | positive |
| Minimum outward Q, mm²/s | 3.34e−5 | positive |
| Minimum element drop, kPa | 0.0165 | positive |
| Inversions, invalid radii or nonpositive volumes | 0 | 0 |

Effective radial stress ranges from −1.713 to +2.220 kPa, so the test includes tensile and compressive states.

## Strong control

The strongest control uses the same converged full C++ solver, pressure corrections, optical drift, both modes, missing-channel masks, scaled sensitivities and bounded soft-L1 optimization. It estimates all unknowns and uses every available measurement. Its component-wise robust loss is a standard alternative to the oracle's frame rejection. It passes all physical checks and the pooled pressure limit. Nine regimes miss at least one ceiling, six miss at least two and four independently miss both flux and hoop stress. The status counts regimes with at least two misses. The raw logs contain every per-axis value.

| Regime | Strong control missed individual ceilings |
|---|---|
"""
for k in regimes:
    report+=f"| {k} | {', '.join(s[k][7:]) or 'none'} |\n"
Path('A-REPORT.md').write_text(report.replace('asynchronous-in-order steady','steady').replace('condenses the radii and flux, in contrast to the full displacement, flux and radii system in C++','condenses the radii and flux. C++ retains the full displacement, flux and radii system'))
seed=json.loads(Path('seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['moving-boundary arterial finite elements','anisotropic hyperelastic stress and residual pre-stretch','porosity-dependent filtration and radial pressure closure','multi-sensor inverse calibration and held-out inflation predictions'],wrong_controls_failed=4,strong_baseline_failed_regimes=twice)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
