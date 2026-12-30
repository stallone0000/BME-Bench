import json,re
from datetime import datetime
from pathlib import Path
root=Path(__file__).resolve().parent
a=root.parent
def read(d):
    return json.loads((root/d/'results.json').read_text())
def numbers(d):
    return [x for x in read(d)['cases'] if 'value' in x]
def info(d):
    text=(root/d/'log').read_text()
    return [float(re.search(k+r' ([.\d]+)',text)[1]) for k in ('elapsed_ms','memory_peak','reward')]
def margin(x):
    return 100*(1-x['value']/x['limit'])
out=[]
def write(s=''):
    out.append(s)
write((root/'architecture.md').read_text())
write('## Verification\n')
write('| Run | Reward | Passed / 91 | Seconds | Peak bytes | Failed regimes | Failed pooled axes |')
write('|---|---:|---:|---:|---:|---|---|')
controls=['nop','standalone_bypass','decoupled_or_static','half_power','strong_competent_baseline']
oracles=['dev1','dev2','fresh1','fresh2']
for d in oracles+controls:
    ms,peak,reward=info(d)
    data=read(d)
    assert reward==float(d in oracles) and peak<3*1024**3 and data['counts']['total']==91
    failed=[x for x in numbers(d) if not x['ok']]
    regimes=list(dict.fromkeys(x['family'] for x in failed if x['family']!='pooled'))
    pooled=[x['name'] for x in failed if x['family']=='pooled']
    write(f"| {d} | {reward} | {data['counts']['pass']} | {ms/1000:.3f} | {peak:.0f} | {', '.join(regimes) or 'None'} | {', '.join(pooled) or 'None'} |")
    if d in oracles:
        assert ms<=120000 and min(map(margin,numbers(d)))>=15
    if d==controls[-1]:
        assert len(regimes)>=4 and len(pooled)>=2
        assert all(x['ok'] for x in data['cases'] if 'value' not in x)
        count=len(regimes)
write('\nThe strong control missed the following individual limits.\n')
write('| Regime | Axis | Error | Ceiling |')
write('|---|---|---:|---:|')
for x in failed:
    if x['family']!='pooled':
        write(f"| {x['family']} | {x['name']} | {x['value']:.9f} | {x['limit']:.9f} |")
write('\n## Oracle margins\n')
write('Each cell gives 100 × (1 − error / ceiling) in percent. The 13 discrete checks comprise source authentication and all twelve physical and interface checks. All 13 passed on each oracle run. Binary checks have no numerical margin. Local ceilings protect against the worst recording. Easier recordings can have larger margins. Full precision errors and limits are in each recheck run’s results.json.\n')
for name,d,d2 in [('Original', 'dev1','dev2'),('Independent','fresh1','fresh2')]:
    assert (root/d/'results.json').read_bytes()==(root/d2/'results.json').read_bytes()
    rows=numbers(d)
    assert len(rows)==78
    write(f"### {name} suite\n\nMinimum of all 78 margins was {min(map(margin,rows)):.4f}%. Both results files were byte-identical.\n")
    write('| Regime | Short | Archive | Change | System | Missing | Motion |')
    write('|---|---:|---:|---:|---:|---:|---:|')
    for i in range(0,78,6):
        write('| '+rows[i]['family']+' | '+' | '.join(f'{margin(x):.3f}' for x in rows[i:i+6])+' |')
    write()
    write('| Pooled axis | Error | Ceiling |')
    write('|---|---:|---:|')
    for x in rows[-6:]:
        write(f"| {x['name']} | {x['value']:.10f} | {x['limit']} |")
    write()
write(f"The 600 s timeout covers {600000/max(info(d)[0] for d in oracles):.2f} times the longest offline oracle verification.")
native=sorted((root/'native').glob('*/*/verifier/results.json'))[-1]
assert native.read_bytes()==(root/'dev1/results.json').read_bytes()
trial=json.loads((native.parents[1]/'result.json').read_text())
assert trial['exception_info'] is None and trial['verifier_result']['rewards']['reward']==1.
timing=trial['verifier']
seconds=(datetime.fromisoformat(timing['finished_at'])-datetime.fromisoformat(timing['started_at'])).total_seconds()
assert seconds<=120
write(f"Native verification took {seconds:.3f} s, giving {600/seconds:.2f}× timeout headroom.")
write(f"Native Harbor returned 1.0 and identical results in recheck/{native.relative_to(root)}.")
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Censored BOLD packet and sliding Pearson correlations','Two-scale component and bidirectional temporal scans with rotary transforms','Motion covariance, leakage, polarity and masked activation inversion','Spatially coupled estimation of rank-constrained packet correlations'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
