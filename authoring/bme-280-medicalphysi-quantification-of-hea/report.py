from pathlib import Path
import json, re, hashlib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
meta=json.loads((a/'seed_spec.json').read_text())
labels=['Skin','Detail','Target','Mask','Area','Trend']
limits=[.172,.068,.179,.172,.188,.188]
caps=[.202,.084,.209,.204,.220,.260]
def read(name):
    log=(a/'runs'/name).read_text()
    runtime,peak,reward=re.findall(r'elapsed=(\d+) peak=(\d+) reward=(\d\.\d)',log)[0]
    data=next((json.loads(line) for line in log.splitlines() if line.startswith('{')), {})
    data.update(name=name,runtime=int(runtime),mem=int(peak)/2**20,score=float(reward))
    return data
dev,repeat,stress,repeat2=[read(f) for f in ('finaldev2','finaldev3','unseen1','unseen2')]
for x,y in [(dev,repeat),(stress,repeat2)]:
    assert all(x[k]==y[k] for k in ['pooled','groups','hard','seed','reward'])
controls=[read(f) for f in ('nop','standalone_bypass','decoupled_or_static','strong_competent_baseline')]
strong=controls[-1]
def bad(x,limits):
    return [label for label,r,m in zip(labels,x,limits) if r>m]
def counts(data):
    return [len(bad(g,caps)) for g in data['groups']]
def margin(x,m):
    return 100*(1-x/m)
def worst(x):
    return [max(col) for col in zip(*x['groups'])]
kill=sum(n>=2 for n in counts(strong))
report=[]
add=report.append
add('''# Role A engineering report

## Scope and execution

The task extends the serial RT contour pipeline. It measures anatomy on controlled neck phantoms and does not prescribe treatment. The full-text rationale and source correspondence are in PROVENANCE.md. Each trial processes 144 individual histories with 720 acquired CBCT volumes in polar sampling. One observation contains 33 HU samples per ray across 18–22 axial planes and 72–88 angles. The planning skin, jaw landmark, nominal perforated shell and paired lateral target fronts are known.

A translated, evolving polygonal surface is intersected with rays in scanner space. Partial volume mixes tissue and an elastically displaced shell. Detector rings, streaks, correlated landmark errors, shading, finite resolution, noise and missing sectors obscure the edge. The twelve regimes emphasize diffuse loss, focal regression, swelling, noisy blur, setup and bone mismatches, wide truncation, dense contact, streak bursts, mixed reversal, noisy truncation, combined misalignment and dropout, and dense-shell blur with focal loss. Each mixes all three horizons with independent anatomy. Measurements require angular detail, pointwise registration, 3D target exposure, sector maxima and longitudinal area change to coexist on a single surface. A threshold edge can land on the shell. Excess smoothing can flatten a focal loss or bias a sector maximum.

The worker obtains contours only through helpers.recover. Its output is validated, then the verifier constructs a separate fixed copy of the geometry code from the hash-checked starter prefix. Geometry runs twice per history on estimates and truth. helpers.measure uses original slice spacing, z clipping, mandible location, neck trimming, signed split and 3D KD queries. get_slopes decodes actual fractions for the batched slope. geometry_check.py independently checked analytical cylinders, target crossings including contact, brute-force distances on irregular surfaces, polygon areas, trends and malformed outputs. Harbor TaskConfig parsed task.toml. No end-to-end agent trial was used.

## Engineering decisions

The reference estimates concentric interference on detached portions of the profiles, fits local axial amplitudes, compares contact and separated polymer models, corrects paired landmark motion and regularizes changes with spatial curvature and a fraction-dependent prior. The independent spline baseline estimates rings from centered tail samples with cubic basis functions and spatial shrinkage, solves sub-voxel tissue transitions by iteratively reweighted fits with moving polymer, estimates translation robustly, resamples the registered contour and fills gaps with spatial and temporal estimates. Both see only the documented arrays.

An early phantom without coherent rings failed to discriminate these methods. A pre-optimization development validation on seed 923587 took 129 s under contention. Factoring trigonometric basis functions and compiling the profile fit reduced that pilot to 49 s. It was a development diagnostic. The final independent seed is the first 32 bits of SHA-256 of the task ID followed by /final-independent, in big-endian order. The final thresholds were frozen before running that seed.

## Pooled error and headroom

Headroom is 100 × (limit − error) / limit. The six pooled axes bind. Regime and single-point safeguards are separate vetoes. Numbers below are rounded for display only.

| Axis | Limit | Dev | Margin | Independent | Margin | Regime cap | Worst dev | Worst independent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for label,m,d,s,c,wd,ws in zip(labels,limits,dev['pooled'],stress['pooled'],caps,worst(dev),worst(stress)):
    add(f'| {label} | {m:.3f} | {d:.8f} | {margin(d,m):.2f}% | {s:.8f} | {margin(s,m):.2f}% | {c:.3f} | {wd:.7f} | {ws:.7f} |')
add('''
| Pointwise veto | Limit mm | Dev max | Independent max |
|---|---:|---:|---:|''')
for i,(name,cap) in enumerate(zip(['Surface','Missed protrusion'],[4.5,3.5])):
    add(f"| {name} | {cap} | {dev['hard'][i]:.8f} | {stress['hard'][i]:.8f} |")
add('''
| Run | Seed | Reward | Elapsed s | Peak MiB | Timeout factor |
|---|---:|---:|---:|---:|---:|''')
for r in [dev,repeat,stress,repeat2]:
    add(f"| {r['name']} | {r['seed']} | {r['score']} | {r['runtime']} | {r['mem']:.1f} | {600/r['runtime']:.1f}× |")
add('''
All six pooled values, all 72 per-regime values and both maxima matched exactly across repeats on each seed. Elapsed time includes worker initialization. Memory is the container cgroup peak. The 600 s verifier ceiling is a guard only.

## Controls

| Control | Reward | Skin | Detail | Target | Mask | Area | Trend | Regimes over ≥2 caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for r in controls:
    vals=' | '.join(f'{v:.7f}' for v in r['pooled']) if 'pooled' in r else ' | '.join(['—']*6)
    num=sum(n>=2 for n in counts(r)) if 'groups' in r else 'interface'
    add(f"| {r['name']} | {r['score']} | {vals} | {num} |")
add('''
The untouched module and the standalone segmentation program both leave the core entry point unimplemented. The standalone program passed its own shape smoke. The static control uses a single air transition and planning fallback. The full baseline failed pooled '''+', '.join(bad(strong['pooled'],limits))+f". Its maximum surface and protrusion errors were {strong['hard'][0]:.6f} and {strong['hard'][1]:.6f} mm. It violated at least two regime caps in {kill} regimes.")
add('''
| Zero-based regime | Strong baseline cap violations |
|---|---|''')
for i,g in enumerate(strong['groups']):
    add(f"| {i} | {', '.join(bad(g,caps)) or 'none'} |")
add('''
## Reproduction

Run bash build.sh from this folder. Run bash gate.sh oracle 31071 and bash gate.sh oracle 288432573 twice each. Replace oracle by a control name with seed 31071 for the negative controls. The runner mounts the private control directory, solution and tests outside the image, uses the prescribed tag, two CPUs, thread limits, 3 GiB memory and no network, and changes only the test seed in the temporary verifier for independent validation. Logs in runs retain unrounded per-regime values. The image can be removed after verification.
''')
(a/'A-REPORT.md').write_text('\n'.join(report))
print('\n'.join(report[1:7]),kill)
assert kill>=4 and all(r['score']==0. for r in controls)
for r in [dev,repeat,stress,repeat2]:
    assert r['score']==1. and r['runtime']<=120 and r['mem']<=3072
    assert all(15<=margin(v,m)<=24 for v,m in zip(r['pooled'],limits))
status=dict(status='ready_for_b',task_id=a.name,subdomain=meta['subdomain'],stack=meta['stack'],gpu_required=False,repo_url=meta['repo_url'],commit_sha=meta['head_sha'],real_system_mechanisms=['CBCT polar profile skin recovery under shell contact and truncation','rigid setup correction','signed 3D target and mask-to-skin distances','mandible-referenced neck area and fraction trend'],wrong_controls_failed=4,strong_baseline_failed_regimes=kill)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
