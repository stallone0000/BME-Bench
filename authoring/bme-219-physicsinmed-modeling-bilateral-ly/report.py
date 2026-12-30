from pathlib import Path
import json, hashlib
import numpy as np
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
seed=json.loads((root/'seed_spec.json').read_text())
names=['Ipsilateral salivary','Contralateral salivary','Swallowing','Bath','Residual']
spec=(task/'tests/grade.py').read_text()
def limit(name):
    return np.array(json.loads(spec.split(name+' = np.array(')[1].split(')')[0].replace('[.','[0.').replace(',.',',0.')))
pool,group=limit('POOL'),limit('GROUP')
def read(label):
    return (root/(label+'.log')).read_text().splitlines()
def metrics(label):
    lines=read(label)
    rows=np.array([[float(x) for x in line.split()[2:7]] for line in lines if line.startswith('group ')])
    assert rows.shape==(12,5)
    return rows
def rewards(label):
    return read(label)[-2]
def fmt(a):return ' | '.join(f'{x:.6f}' for x in a)
runs=['oracle1','oracle2','unseen1','unseen2']
for label in runs:
    assert rewards(label)=='1.0'
for i in [0,2]:
    assert np.array_equal(metrics(runs[i]),metrics(runs[i+1]))
bad=['nop','standalone_bypass','decoupled_or_static','strongfinal']
assert all(rewards(label)=='0.0' for label in bad)
s=metrics('strongfinal')
failed=(s>group).sum(1)
multi=int((failed>=2).sum())
assert multi>=4 and (s.mean(0)>pool).sum()>=2
report=[]
add=report.append
add('''# Role A validation

## Scope and integration

This CPU task couples an untreated-neck binary drainage model to robust inverse planning. The official numerical implementation is reduced to its binary graph, edges, cached transition tensors, observation confusion matrices and side and paired state methods. The delivered assessment uses the actual joint posterior method once per parameter draw. Its results and the two local evidence calls are observed in a separate worker. A second process checks 256 states and 256 field risks per draw by independent full-state products and event indicators. It receives numeric results only and recomputes every delivery metric. Core source prefixes are pinned in tests/core.sha256. This guards ordinary bypasses and wrong implementations. The shared root container is not a security boundary against malicious tampering.

The oracle uses a subset mass transform on each paired posterior. It favors minimum field size then lower mean joint risk among credible fields. It identifies dominant targets of the library columns, searches 160 directional patterns with four randomized coordinate sweeps, and optimizes the chosen protected subregions through a robust linear program with scenario envelopes, a worst-structure term and integral exposure penalty. Randomization uses a fixed generator seed. With 18 options at each of six target levels there are 34,012,224 one-direction configurations even before mixing beams or considering alternative contours. No optimality claim is needed.

The paper supplies the binary clinical mechanism and uncertainty criterion. The shaped-field and setup response model is a synthetic extension. The two salivary regions and the swallowing structure use finite-width angular footprints, leakage, penumbra and projected shifts. Three samples per target and four cord samples receive cross-dose. These are reduced-order test matrices, without calibrated patient geometry or validated clinical dose limits. See PROVENANCE.md for the boundary between supplied sources and new work.

## Hidden suite and validation

Each of 12 regimes has 40 phantoms, each with 48 paired parameter draws, two observation channels, 144 shuffled columns and three setup scenarios. In order, the regimes cover early N0, ipsi II, ipsi II+III, advanced bilateral II, advanced ipsi II with missing distal evidence, stringent early N0, advanced II+III, isolated contra II, permissive advanced N0, advanced multi-level bilateral, early nonadjacent ipsi disease and advanced isolated ipsi III. tests/phantom.py fixes their missingness, confirmation, distal sensitivity, setup shifts and penumbra. Thresholds span 0.02 to 0.20. Seed 83 supplies the dev suite. Initial stress seed 241227 exposed a 24.36% maximum-regime margin for ipsilateral salivary dose. Its limit was reduced from 0.195 to 0.194. The oracle was unchanged. Fresh seed 642981 regenerates the parameters, calibration, field geometry and delivery coefficients independently, with the same regime definitions and frozen solution. No stress fixtures enter the image.

Harbor 0.28.0 loaded the task configuration with two CPUs, no GPU and in-container verification. Only the authorized ARM64 base is used. From the benchmark root, build the environment using the specified dev tag, then run the private run.sh with a log label, control name or oracle, and optional seed. Default runs execute tests/test.sh. Stress runs select the seed argument of the same tests/grade.py in an isolated interpreter with the same 570 second cutoff. No network or GPU is used. Each run uses a fresh 2 CPU container limited to 3 GiB and the four requested thread settings.

| Run | Reward | Grading seconds | Peak cgroup MiB | 600 s ratio |
|---|---:|---:|---:|---:|''')
for label in runs:
    lines=read(label)
    sec=float(next(x for x in lines if x.startswith('seconds')).split()[1])
    peak=int(lines[-1])/2**20
    assert sec<120 and peak<3072
    add(f'| {label} | {rewards(label)} | {sec:.3f} | {peak:.2f} | {600/sec:.1f}× |')
add('''
All 60 regime means match exactly between repeats for each seed. Headroom is 100 × (limit − result) / limit for each upper-bound score. Worst is the maximum of the twelve regime means, separately per column.

| Gate | Axis | Limit | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|''')
for mode,bound,fn in [('Pooled',pool,np.mean),('Worst',group,np.max)]:
    a,b=[fn(metrics(x),axis=0) for x in ['oracle1','unseen1']]
    for name,x,y,z in zip(names,a,b,bound):
        add(f'| {mode} | {name} | {z:.3f} | {x:.7f} | {100*(1-x/z):.2f}% | {y:.7f} | {100*(1-y/z):.2f}% |')
        print(mode,name,100*(1-x/z),100*(1-y/z))
        assert all(.15 <= 1-v/z <= .24 for v in (x,y))
add('''
Hard feasibility is checked separately. Private boundary_check.py independently exercises both probability outputs, weight, coverage, hot spot, cord, organ, strict risk equality and positive inclusion failures. The strict risk comparison rejects equality and accepts the next representable larger tolerance on its fixture. All four runs passed all 480 cases each. No slack allowance is used for integer or event tests. Exact dose coverage can be active at the solution.

| Requirement | Per suite | Violations |
|---|---:|---:|
| Per-draw recorded joint result and complete posterior and miss arrays, absolute tolerance 2e-9 | 23,040 draws | 0 |
| Both sides assessed and all outputs finite, shaped and typed | 480 cases | 0 |
| Every positive prescribed and linearly interpolated 97.5th percentile strictly below tolerance | 480 cases | 0 |
| Weights in [0,1.5] within 1e-7 | 69,120 weights | 0 |
| Included targets ≥1, all targets ≤1.32, cord ≤0.65, functional structures ≤0.95 within 1e-6 | 1,440 setups | 0 |

## Mechanical controls

The private controls use the same Docker tag, test harness and dev cases. The standalone script independently computes the full distribution and invokes the inverse planner on the smoke case, leaving the assessed package untouched. The static and strong controls share the exact inference code and robust LP implementation with the oracle. The static plan optimizes full organ envelopes for a minimum-cardinality mask. The strong variant screens every feasible field by incident costs and residual risk, then optimizes three shortlisted contours with full-volume LP initialization, iterative spared-volume active sets, up to nine solves per candidate and best-iterate retention. It satisfies all hard checks. Quantitative failures therefore measure planning quality.

| Control | Reward | Failed pooled axes | Regimes failing ≥2 axes |
|---|---:|---|---:|
| nop | 0.0 | Starter assessment unimplemented | n/a |
| standalone_bypass | 0.0 | Independent module never reaches required entry point | n/a |''')
for label,title in [('decoupled_or_static','decoupled_or_static'),('strongfinal','strong_competent_baseline')]:
    x=metrics(label)
    add(f'| {title} | 0.0 | '+', '.join(np.array(names)[x.mean(0)>pool])+f' | {((x>group).sum(1)>=2).sum()} |')
add('''
| Control / regime | Ipsi | Contra | Swallow | Bath | Residual | Failures |
|---|---:|---:|---:|---:|---:|---:|''')
for label in ['decoupled_or_static','strongfinal']:
    x=metrics(label).mean(0)
    add(f'| {label} pooled | '+fmt(x)+f' | {sum(x>pool)} |')
for i,x in enumerate(s):
    add(f'| Strong {i} | '+fmt(x)+f' | {failed[i]} |')
add('''
Full-precision logs accompany this report. The strong baseline count in A-STATUS.json uses the stricter two-or-more-axes definition. No external agent trial has been run. Mechanical control failures are evidence of discrimination, not a guarantee against a future solver.''')
(root/'A-REPORT.md').write_text('\n'.join(report)+'\n')
status=dict(status='ready_for_b',task_id=root.name,subdomain='T10_TDST',stack='physics-robotics',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['paired binary lymphatic drainage and multimodal diagnosis','draw-wise joint occult disease risk under field exclusion','robust inverse planning under setup shifts and functional subvolume constraints'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
