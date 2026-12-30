from pathlib import Path
import json,re
a=Path.cwd()
t=a.parent.parent/'tasks'/a.name
base=a/'results/release'
def load(name):
    p=base/name
    data=json.loads((p/'results.json').read_text())
    data['reward']=float((p/'reward.txt').read_text())
    log=(p/'run.log').read_text()
    data['seconds']=int(re.search('elapsed_ns=(\\d+)',log)[1])*1e-9
    data['peak']=int(re.search('peak_bytes=(\\d+)',log)[1])
    data['scores']={(r['family'],r['name']):r for r in data['cases'] if 'value' in r}
    return data
names=['oracle1','oracle2','oracle-fresh1','oracle-fresh2','nop','standalone_bypass','decoupled_or_static','regularized','strong_competent_baseline']
dev,repeat,fresh,again,*controls=all_runs=[load(n) for n in names]
assert dev['cases']==repeat['cases'] and fresh['cases']==again['cases']
strong=controls[-1]
assert all(x['reward']==1 for x in all_runs[:4]) and not any(x['reward'] for x in controls)
def misses(x,scope):
    return [k for k,r in x['scores'].items() if not r['pass'] and (k[0]=='Pooled')==scope]
from collections import Counter
counts=Counter(k[0] for k in misses(strong,False))
assert sum(n>=2 for n in counts.values())>=4
lines=[(a/'architecture.md').read_text()]
def add(s=''): lines.append(s)
add('| Run | Reward | Passed / total | Pooled misses | Regime misses | Seconds | RSS bytes | Cgroup peak bytes |')
add('|---|---:|---:|---:|---:|---:|---:|---:|')
for n,x in zip(names,all_runs):
    c=x['counts']
    add(f"| {n} | {x['reward']} | {c['pass']} / {c['total']} | {len(misses(x,True)) if x['scores'] else '—'} | {len(misses(x,False)) if x['scores'] else '—'} | {x['seconds']:.3f} | {x['peak_bytes']} | {x['peak']} |")
add()
for x in [dev,fresh]:
    dec=[c for c in x['cases'] if 'clean' in c]
    add(f"Of {len(dec)} windows on the {'development' if x is dev else 'fresh'} suite, {sum(abs(c['clean'])>=3 for c in dec)} had confident clean margins. All retained strict sign.\n")
slow=max(x['seconds'] for x in all_runs[:4])
add(f'The slowest oracle took {slow:.3f} s. The 540 s guard allows {540/slow:.2f}× that time and Harbor allows {600/slow:.2f}×. Both repeats matched every case exactly.\n')
add(f'The independent optimizer exceeded two or more ceilings in {sum(n>=2 for n in counts.values())} regimes.\n')
extra=controls[-2]
extra_counts=Counter(k[0] for k in misses(extra,False))
assert sum(n>=2 for n in extra_counts.values())>=4
assert all(r['pass'] for r in strong['cases'] if 'value' not in r)
add('The unchanged optimizer passed all 366 structural, per-window and memory checks. It failed on fidelity alone.\n')
add(f"The regularized solver failed {len(misses(extra,True))} pooled comparisons and {len(misses(extra,False))} individual session comparisons. It missed at least two axes in {sum(n>=2 for n in extra_counts.values())} regimes.\n")
add('## Binding headroom\n')
add('| Axis | Dev pooled | Dev worst session | Fresh pooled | Fresh worst session |')
add('|---|---:|---:|---:|---:|')
for axis in ['Field','Erased','Gain','Weights']:
    values=[]
    for run in [dev,fresh]:
        for pooled in (True,False):
            ratio,key=max((r['value']/r['limit'],f) for (f,k),r in run['scores'].items() if k==axis and (f=='Pooled')==pooled)
            values.append(f"{100*(1-ratio):.2f}%" + ('' if pooled else ' ('+key+')'))
    add('| '+axis+' | '+' | '.join(values)+' |')
add()
add('All binary checks passed for both oracle suites. There are five source checks, 72 each for support, controller, alignment, graph and decision, and one memory check. Binary checks have no percentage slack.\n')
add('## Numerical evidence\n')
add('Headroom is 100 × (1 − score / ceiling). All comparisons use unrounded values. Bold entries failed. Each individual session is tested against the regime ceiling.\n')
add('| Scope | Axis | Ceiling | Development | Room | Fresh | Room | Independent optimizer |')
add('|---|---|---:|---:|---:|---:|---:|---:|')
for k,r in dev['scores'].items():
    bound=r['limit']
    x,y,z=[v['scores'][k]['value'] for v in (dev,fresh,strong)]
    z=f'{z:.7g}' if z<=bound else f'**{z:.7g}**'
    add(f'| {k[0]} | {k[1]} | {bound:g} | {x:.7g} | {100*(1-x/bound):.2f}% | {y:.7g} | {100*(1-y/bound):.2f}% | {z} |')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((a/'development/A-STATUS-r1.json').read_text())
status={k:status[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha','real_system_mechanisms')}
status.update(status='ready_for_b', round=2, wrong_controls_failed=len(controls), strong_baseline_failed_regimes=sum(n>=2 for n in counts.values()),oracle_checks=dev['counts']['total'],oracle_runs=4,slowest_oracle_verifier_seconds=slow,oracle_reward=1.0,identical_cases=True)
status.update(evidence='results/release',peak_sampled_bytes=max(r['peak_bytes'] for r in all_runs),oracle_runs_per_suite=2,controls=dict(zip(names[4:],[x['reward'] for x in controls])),continuous_limits=len(dev['scores']),internal_timeout_seconds=540)
status['headroom_percent']={}
for label,x in [('dev',dev),('fresh',fresh)]:
    status['headroom_percent'][label]={}
    for (family,axis),r in x['scores'].items():
        key=('pooled_' if family=='Pooled' else 'worst_')+axis
        table=status['headroom_percent'][label]
        table[key]=min(table.get(key,100),100*(1-r['value']/r['limit']))
    print(label,table)
    assert all(15<=v<=24 for v in table.values())
assert slow<=120
assert all(x['peak']<=3*1024**3 for x in all_runs)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
