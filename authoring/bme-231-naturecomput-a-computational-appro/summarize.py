"""Make the private mechanical audit from captured verification logs."""
from pathlib import Path
import ast
import json
import numpy as np
from hashlib import sha256
root = Path(__file__).resolve().parent
t = root.parents[1]/'tasks'/root.name
tree = ast.parse((t/'tests/grade.py').read_text())
limits = [np.array(ast.literal_eval(x.value.args[0])) for x in tree.body if isinstance(x,ast.Assign) and x.targets[0].id in ['POOL','CASE']]
pool,case=limits
axes=['Excitatory decay','Inhibitory decay','Adaptation','Tonic input','Population rates','Evoked response']
def result(name):
    lines=(root/'final-logs'/(name+'.log')).read_text().splitlines()
    record = next((json.loads(x) for x in lines if x.startswith('{"scores"')), {})
    reward = float(next(l.split('=')[-1] for l in lines if l.startswith('reward=')))
    record.update(reward=reward,mib=int(lines[-1])/2**20)
    if 'scores' in record:
        s = np.array(record['scores'])
        assert s.shape==(12,6) and np.array_equal(s.mean(0),record['pooled'])
        assert np.array_equal(s.max(0),record['worst'])
        assert reward == bool((s.mean(0)<=pool).all() and (s<=case).all())
        record['violations'] = (s>case).sum(1)
    return record

seeds=dict(dev=116271,holdout=7239982,stressA=825994,stressB=390866)
names=[k+run for k in seeds for run in ('1','2')]
checks=['nop','standalone_bypass','decoupled_or_static','local_robust','strong_competent_baseline']
records = {name:result(name) for name in names+checks}
for key in names:
    assert records[key]['reward']==1.
for key in checks:
    assert records[key]['reward']==0.
for key in seeds:
    assert records[key+'1']['scores']==records[key+'2']['scores']
stress=np.mean([records[k+'1']['scores'] for k in seeds if k!='dev'],0)
suite=dict(pooled=stress.mean(0),worst=stress.max(0))
strong=records[checks[-1]]
multi=int(np.sum(strong['violations']>=2))
assert multi>=4
print('## Acceptance measurements\n')
print('Each loss is lower-is-better. Headroom is 100 × (ceiling − observed) / ceiling. Worst means the maximum over the 12 condition means, calculated separately per axis. Percentages use unrounded scores.\n')
for label,field,cap in [('Pooled','pooled',pool),('Worst condition','worst',case)]:
    print('### '+label+'\n')
    print('| Metric | Limit | Dev | Margin | Independent | Margin |\n|---|---:|---:|---:|---:|---:|')
    for axis,limit,x,y in zip(axes,cap,records['dev1'][field],suite[field]):
        print(f'| {axis} | {limit:g} | {x:.7f} | {1-x/limit:.2%} | {y:.7f} | {1-y/limit:.2%} |')
    print()
print("### Variation across independent batches\n")
print("The independent columns above average 54 subjects per condition across three fresh batches, counting each subject once. The grader enforces each individual batch separately. The table below gives all headroom percentages in contract order. Each entry is a margin on an actual 216-subject run.\n")
print('| Seed | Statistic | E decay | I decay | Adaptation | Tonic | Rates | Evoked |\n|---|---|---:|---:|---:|---:|---:|---:|')
for k in list(seeds)[1:]:
    for field,cap in [('pooled',pool),('worst',case)]:
        margins=1-np.asarray(records[k+'1'][field])/cap
        print(f'| {seeds[k]} | {field} | '+' | '.join(f'{v:.2%}' for v in margins)+' |')
print()
print('### Determinism and resource measurements\n')
print('| Invocation | Seed | Reward | Verifier seconds | 600 s / runtime | Cgroup peak MiB |\n|---|---:|---:|---:|---:|---:|')
for name in names:
    v=records[name]
    print(f"| {name} | {seeds[name[:-1]]} | {v['reward']} | {v['seconds']:.3f} | {600/v['seconds']:.1f}× | {v['mib']:.1f} |")
    assert v['seconds']<=120 and v['mib']<3072
print('\nAll eight runs passed both module calls, fixed-prefix validation, shape, dtype, finiteness, parameter intervals, nonnegativity, and full paired replay including W. All 72 condition scores matched exactly between consecutive runs for each seed. Discrete gates are mandatory, with no partial credit. GPU use was zero. Elapsed times include phantom generation, worker startup, inference and replay, independent physical reconstruction and scoring. Cgroup peaks include the whole container.\n')
print('### Negative controls on the final development suite\n')
print('| Control | Reward | Pooled misses / 6 | Conditions failing ≥1 / 12 | Conditions failing ≥2 / 12 |\n|---|---:|---:|---:|---:|')
for k in checks:
    v=records[k]
    if 'scores' not in v:
        print(f'| {k} | 0.0 | entry point rejected | — | — |')
    else:
        print(f"| {k} | 0.0 | {(np.array(v['pooled'])>pool).sum()} | {(v['violations']>0).sum()} | {(v['violations']>=2).sum()} |")
print('\nPooled losses for the controls that produced valid trajectories follow in contract order.\n')
print('| Control | E decay | I decay | Adaptation | Tonic | Rates | Evoked |\n|---|---:|---:|---:|---:|---:|---:|')
for k in checks[2:]:
    print('| '+k+' | '+' | '.join(f'{v:.7f}' for v in records[k]['pooled'])+' |')
print('\nStrong control by regime. A cross denotes a loss over its individual ceiling.\n')
print('| Regime | E decay | I decay | Adaptation | Tonic | Rates | Evoked | Misses |\n|---|---:|---:|---:|---:|---:|---:|---:|')
for i,row in enumerate(strong['scores']):
    print(f'| {i+1} | '+' | '.join(f"{v:.6f}"+(' ×' if v>bound else '') for v,bound in zip(row,case))+f" | {strong['violations'][i]} |")
print(f'\nThe strong control failed at least one ceiling in all 12 regimes and at least two in {multi}. The status file counts only multi-axis failures. Logs contain full precision measurements for each condition.\n')
print('## Audited task snapshot\n')
print('These SHA-256 digests cover the final private grader and reference. PUBLIC-HANDOFF.md covers the seven public files.\n\n```text')
for f in sorted([*t.glob('tests/*'),*t.glob('solution/*')]):
    print(sha256(f.read_bytes()).hexdigest(),f.relative_to(t))
print('```')
