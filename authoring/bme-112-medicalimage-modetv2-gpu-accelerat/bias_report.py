from pathlib import Path
import json, re
from datetime import datetime
base=Path(__file__).resolve().parent
t=base.parents[1]/'tasks'/base.name
p=base/'repair/bias'
def read(d):
    return json.loads((d/'results.json').read_text())
harbor=next(p.glob('jobs/*/*/verifier'))
timing=json.loads((harbor.parent/'result.json').read_text())['verifier']
duration=(datetime.fromisoformat(timing['finished_at'])-datetime.fromisoformat(timing['started_at'])).total_seconds()
runs=[p/'clean1',p/'clean2',harbor]
data=[read(d)['cases'] for d in runs]
rows=data[0][1:]
assert all(r[1:]==rows for r in data) and all(r['pass'] for r in rows)
assert rows==read(base/'repair/frozen-pass')['cases'][1:]
limits=[list(map(float,l.split('|')[-3:-1])) for l in (t/'environment/CONTRACT.md').read_text().splitlines() if l.startswith('| ') and ' | 0.' in l]
assert len(limits)==5
for line,key in zip(zip(*limits),['MEAN','MAX']):
    assert list(line)==json.loads(re.search(key+r' = (.*)',(t/'tests/evaluate.py').read_text())[1].replace('[.','[0.').replace(',.',',0.'))
report="""# Role A repair of bidirectional registration

## Failure and correction

The original solution reproduced 16/18 on the independent suite. Spatial gain variation led to excessive second differences in the estimated displacement, including outside the tissue mask. Pairs 8 and 9 measured 0.007257449 and 0.006845177 inverse mm. A spline weight of 400 passed but left under 5% bending margin. The final head uses a uniform free-endpoint curvature penalty of 800 on all three axes for every scan. It forms the small filter matrices in CPU float64 and applies them to CUDA float32 fields. Six corrections solve for a stationary update that realizes the smoothed, inverse-consistent map through the installed decoder. This trades some tissue accuracy for smoother fields. Mean RMS rose from 0.0710 to 0.0875 mm.

The solution passed the original frozen tests before calibration (repair/frozen-pass). The 0.00470 per-pair bending limit stays fixed. Nine other limits were tightened together in the contract and evaluator to keep the five mean and five worst-case margins in range. The frozen evaluator and contract are archived there for comparison. No changes to scans, masks, metrics, seeds, deployment, resource caps or topology rules. The previous B report and frozen hashes describe the pre-repair version.

## Execution

PROVENANCE.md maps the pinned upstream implementation and paper to the GPU kernel, multi-head neighborhood expectation, pyramid and velocity integrator. Two patch projections drive the initial antisymmetric global search and local updates. Robust gain-compensated gradient solves, inverse correction and regularization refine these votes. The installed decoder composes both pull maps with five squarings at each update. This cropped phantom experiment uses deterministic pairwise inference without trained weights or claims of clinical validation.

The isolated worker verifies at least 13 native calls per pair, CUDA float32 tensor contracts, input versions and sensitivity above 1e-5 voxel RMS to removing the modes at each level. Four hashes protect the decoder, operators, kernel source and shared object against ordinary changes. Root access precludes hostile-code isolation. All checks passed across 16 pairs and ten regimes covering oblique motion, breathing, nonlinear response, streaks, spatial bias, lesions, thin slabs, noise, shear and small motion.

## Calibration

Headroom is 100 × (limit − score) / limit. The two fresh offline Docker runs and native Harbor 0.28.0 agree exactly on all 16 score vectors, minima and means. All three returned 18/18 and reward 1.0.

| Axis | Reduction | Score | Limit | Headroom |
|---|---|---:|---:|---:|
"""
for key,lim in zip(rows[-1]['scores'],limits):
    for reduction,value,cap in zip(['Mean','Worst'],[rows[-1]['scores'][key],max(r['scores'][key] for r in rows[:-1])],lim):
        margin=100*(1-value/cap)
        assert 15<=margin<=24
        report+=f'| {key} | {reduction} | {value:.10g} | {cap} | {margin:.2f}% |\n'
gpu=max(r[0]['gpu'] for r in data)
combined=max(r[0]['gpu']+r[0]['rss'] for r in data)
for name,val,cap in [('CUDA reserved bytes',gpu,2**31),('RSS plus CUDA bytes',combined,3*2**30),('Harbor verification seconds',duration,600)]:
    report+=f'| {name} | Peak or elapsed | {val} | {cap} | {100*(1-val/cap):.2f}% |\n'
report+=f"""
Minimum determinant across both full grids was {min(r['min_det'] for r in rows[:-1]):.8f} against a strict positive requirement. Pairs 8 and 9 now measure {rows[8]['scores']['bend']:.10f} and {rows[9]['scores']['bend']:.10f} inverse mm. The verifier timeout is {600/duration:.1f} times Harbor verification time.

## Docker gate

Run gate_bias.sh for the offline build and fresh two-CPU, 3 GiB GPU containers. Logs under repair/bias include the native Harbor job and clean1 and clean2 repetitions. An execution rejection counts as one failed check. Completed runs have one resource check, 16 pairs and one combined mean check. Multi-axis counts distinct regimes with at least two continuous failures on a single pair.

| Run | Passed | Failed | Reward | Multi-axis regimes | Mean failures or rejection |
|---|---:|---:|---:|---:|---|
"""
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','calibrated_lk']
for name,d in zip(['clean1','clean2','Harbor']+controls,runs+[p/c for c in controls]):
    result=read(d)
    counts=result['counts']
    cases=result['cases']
    reward=float((d/'reward.txt').read_text())
    assert reward==float(name not in controls)
    n=len({r['family'] for r in cases[1:-1] if len(set(r['failed'])-{'jacobian'})>=2})
    if name=='strong_competent_baseline':
        strong=n
        assert n>=4
    failures=', '.join(cases[-1].get('failed',[])) or ('starter exception' if len(cases)==1 else 'none')
    report+=f"| {name} | {counts['pass']} | {counts['fail']} | {reward} | {n} | {failures} |\n"
report+="""
Nop leaves the starter untouched. Standalone phase correlation recovers a smoke translation through a separate function which the decoder never imports. Static fusion averages both GPU heads with fixed weights. The strong solver uses symmetric gradients, spacing-aware regularized local systems, conjugate gradients, patch votes and inverse correction. Calibrated LK adds a second comparison with paired intensity normalization. The gate measures these implementations only and cannot predict a future agent's success.
"""
(base/'A-REPORT.md').write_text(report)
seed=json.loads((base/'seed_spec.json').read_text())
status={k:seed[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=True,commit_sha=seed['head_sha'],real_system_mechanisms=['CUDA 3D neighborhood matching','multiscale bidirectional registration','stationary velocity integration and pull-map composition','curvature regularization and inverse consistency'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
