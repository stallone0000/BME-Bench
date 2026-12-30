from pathlib import Path
import json,ast
import numpy as np
from summary121 import get
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','independent']
runs=['oracle1','oracle2','oracle-fresh1','oracle-fresh2']+controls+[c+'-fresh' for c in controls[-2:]]
results={k:get(k+'-release') for k in runs}
grade=Path('/task/tests/grade.py').read_text().splitlines()
limits=[ast.literal_eval(next(line.split('=',1)[1] for line in grade if line.startswith(k+'='))) for k in ['mean','peak']]
axes=list(results['oracle1'][0]['cases'][1]['errors'])
rows=[]
stats=[]
max_time=0
for name,(d,x,mem,reward) in results.items():
    cases=d['cases']
    n=d['counts']['pass']
    elapsed=cases[-1]['seconds']
    failed=[c for c in cases[1:13] if not c['pass']]
    means=[c['name'] for c in cases[13:19] if not c['pass']]
    assert len(cases)==20 and mem<3072 and cases[0]['pass'] and cases[-1]['pass']
    if name.startswith('oracle'):
        assert reward=='1.0' and n==20 and elapsed<=120
        assert np.array_equal(x,results[name[:-1]+'1'][1])
        max_time=max(elapsed,max_time)
    else:
        assert reward=='0.0'
        if name.startswith(('strong','independent')):
            assert len(means)>=2 and sum(len(c.get('failed',[]))>=2 for c in failed)>=4
            assert x.shape==(12,6)
    rows.append(f"| {name} | {reward} | {n} | {20-n} | {len(failed)} | {', '.join(means) or '—'} | {elapsed:.2f} | {mem:.2f} |")
for j,a in enumerate(axes):
    for i,op in enumerate([np.mean,np.max]):
        lim=limits[i][j]
        score=[op(results[k][1][:,j]) for k in ['oracle1','oracle-fresh1','strong_competent_baseline','independent']]
        margins=[100*(1-v/lim) for v in score[:2]]
        assert min(margins)>=15 and max(margins)<=24,(a,i,margins)
        stats.append(f"| {a} | {['mean','max'][i]} | {lim} | {score[0]:.9g} | {margins[0]:.2f}% | {score[1]:.9g} | {margins[1]:.2f}% | {score[2]:.9g} | {score[3]:.9g} |")
print('''# Role A repair verification

## What changed

Both review controls originally scored 20/20. The old contract allowed arbitrarily small channel noise and the review fixtures left 65–84% spare capacity. The revised contract fixes all five instrument scales, describes the pressure ramp, clock and interference, and specifies coherent four-frame registration loss. Pressure-band faults, missing readings, varying optical drift and common clock pickup affect multiple sensors simultaneously. Timing refers to acquisition only. The underlying mechanics remain steady. The offline manifest parses under Harbor 0.28.0 as NO_NETWORK with a shared verifier (logs/manifest.log).

## System and independent certification

The public tree retains the upstream moving grid, state map, cached stretch interpolation, nonlinear anisotropic and volumetric stresses, strain-dependent permeability and coupled assembly. The restored C++ solver applies damped finite-difference Newton steps to displacement, signed line flux and both moving boundaries. The bridge reassembles every result. The verifier compiles a second library directly from hashed kernels without the submitted solver and uses SciPy pressure continuation for the latent states. Validation in a fresh process receives just geometry, recovered constants and exact loads. It cannot reuse fit outputs as states. This measures transport, porosity, pressure and two effective stresses along with apparent deformation through 22 kPa.

The inverse compares both transverse modes and fits seven continuous properties, shared scale drift and latent loads. It treats pickup as instrument uncertainty. After robust fitting, it excludes four complete frames and removes their gauge coordinates from the final Jacobian. An earlier replay exposed instability from those unused columns. The final replay uses a new held-out seed after repairing the rank deficiency. No solver reads fixture metadata or hidden states.

A calibration replay with seed 68137412 had 11.7% headroom on the worst radial stress and about 15% on the worst pressure. Those two limits were changed from 0.00476 and 0.00210 to 0.00501 and 0.00216 kPa before the final holdout. Neither the physics nor the estimator changed between these two draws.

The 12 strata cross thick, thin, steep pre-stretch, low fluid fraction, compliant and stiff specimens with distinct geometry, coupling and acquisition protocols. Seeds 387451 and 93207151 each start a block of twelve independent draws. Both suites share nominal pressure schedules, strata, pickup periods and fault bands. Size, pressure scale, stiffness, nonlinear properties, pre-stretch, reference fluid fraction, permeability, interference amplitude, phase, polarity, reversal, read noise, optical drift, fault sizes and dropout are sampled anew. These checks measure repeatability within this design. They do not guarantee arbitrary sensor distributions or a live agent outcome.

## Docker results

Run `bash finalgate.sh` then `bash publish.sh` from this directory. The build uses bmebench-a-bme-121-biomechanics-a-biphasic-modeling-f:dev on ARM64. Each independent run uses --rm, --network none, two CPUs and 2800 MiB with no extra swap. Tests are copied inside the container to support private permissions. Only SEED changes for fresh runs. See logs/release.sha256 and logs/*-release.log. Peak memory is the entire cgroup including compilation.

| Run | Reward | Passed | Failed | Failed specimens | Failed means | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---|---:|---:|''')
print(*rows,sep='\n')
print(f'''
The 600 s verifier allows {600/max_time:.2f} times the slowest oracle run. Both repetitions have identical full error matrices within each suite. The mandatory discrete checks permit zero misses. Each passing run has 1/1 integrity check, 12/12 finite admissible material vectors, 96/96 states with orientation, positive volume, interior saturation, outward flow, positive pressure drops, residual, endpoint, mid-wall and solid area checks, 72/72 specimen limits, 6/6 means and 1/1 resource check.

The untouched starter and standalone compliance/Darcy estimator leave the required C++ solve incomplete. The optical-only control fixes pre-stretch and transport. The two review controls use the original bounded joint fit with linear then soft L1 refinement. Strong uses the matched C++ solver. Independent uses the reviewer's QR solver. Both complete every physical solve and fail on accuracy.

## Calibration

Headroom is 100 × (1 − error / limit). Max denotes the largest of twelve per-specimen errors. Strong and independent columns show development results.

| Axis | Statistic | Limit | Dev | Margin | Fresh | Margin | Strong | Independent |
|---|---|---:|---:|---:|---:|---:|---:|---:|''')
print(*stats,sep='\n')
