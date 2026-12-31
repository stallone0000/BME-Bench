"""Mechanical checks and private report from frozen Docker evidence."""
from pathlib import Path
import json, hashlib, ast
from collections import Counter

a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
data=a/'checks/r1'
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles=['oracle1','oracle2','fresh1','fresh2']
def read(name):
    root=data/name
    r=json.loads((root/'results.json').read_text())
    assert r['reward']==float((root/'reward.txt').read_text())
    assert r['reward']==float(name not in controls), name
    assert r['counts']['total']==(25 if name=='replay' else 49)
    return r
def trials(r):
    return [c for c in r['cases'] if c['id'].startswith('T')]
def metrics(r):
    return [case['metrics'] for case in trials(r)]
def failed(r):
    return {c['family'] for c in trials(r) if not c['passed']}
def numeric(r):
    return [list(col) for col in zip(*(m.values() for m in metrics(r)))]
def summary(r):
    cols=numeric(r)
    return [[sum(c)/len(c) for c in cols],[max(c) for c in cols]]

ref=read('replay')
j=a.parents[1]/'synth/harbor-jobs/bme-sol-bme-262-iros-smat-staged-r0-a1-1798697801/bme-262-iros-smat-staged-multi-a__tvafRh3'
assert metrics(ref)==metrics(json.loads((j/'verifier/results.json').read_text()))
digest=hashlib.sha256((a/'a-controls/r0_winner/exo_policy.py').read_bytes()).hexdigest()
assert digest=='2a0e51d02f93170d593d59ae578c7449e2f51ac5dfa6edd03efb6432e1b467ad'
v=(d/'tests/verify.py').read_text()
limits=[ast.literal_eval(node.value) for node in ast.parse(v).body if isinstance(node,ast.Assign) and getattr(node.targets[0],'id','') in ['POOLED_CEILINGS','TRIAL_CEILINGS']]
doc=(d/'environment/CONTRACT.md').read_text()
rows=[line for line in doc.splitlines() if line.startswith('| ') and ' | 0.' in line]
assert len(rows)==5
for i,row in enumerate(rows):
    assert [float(x) for x in row.split('|')[-3:-1]]==[list(b.values())[i] for b in limits]
results={name:read(name) for name in oracles+controls}
for name in ['oracle','fresh']:
    x,y=[results[name+str(i)] for i in (1,2)]
    assert metrics(x)==metrics(y) and len(metrics(x))==36
    assert Counter(c['family'] for c in trials(x))==Counter({k:6 for k in set(c['family'] for c in trials(x))})
assert metrics(results['oracle1'])!=metrics(results['fresh1'])
for stem in ('oracle','fresh'):
    initial=json.loads((data/(stem+'24')/'results.json').read_text())
    assert initial['reward']==1. and metrics(initial)==metrics(results[stem+'1'])[:24]
for name in ['fresh1','fresh2']:
    changed=(data/name/'validation.py').read_text().replace('SUITE = 45199712','SUITE = 680241')
    assert changed==v
for name in controls[:2]:
    r=results[name]
    assert len(metrics(r))==36 and len(failed(r))>=4
    assert all(c['passed'] for c in r['cases'] if c['id'].startswith('C'))
    assert not any('violation' in c['detail'] for c in trials(r))
runtime=max(results[n]['wall_sec'] for n in oracles)
assert runtime*4<=560
margins=[]
report=(a/'report-intro.md').read_text()
report+=f"""
## Docker results

The unchanged winning file has SHA-256 `{digest}`. Its archive replay passed {ref['counts']['pass']}/25 in {ref['wall_sec']} s. The 60 individual measurements agree exactly with the Harbor result. The same file was copied whole for the Round 1 run.

| Run | Reward | Checks passed | Regimes with failures | Wall s | Peak MiB |
|---|---:|---:|---:|---:|---:|
"""
for name,r in results.items():
    report+=f"| {name} | {r['reward']} | {r['counts']['pass']}/49 | {len(failed(r))}/6 | {r['wall_sec']} | {r['peak_rss_mib']} |\n"
report+=f"""
Slowest oracle used {runtime:.3f} s, giving {560/runtime:.2f}× headroom against the inner timeout. RSS sums both process peaks. All 180 continuous measurements repeated exactly within each suite.

### Control measurements

| Control | Failed trials | Anatomy | Fidelity | Braking | Assistance | Variation |
|---|---:|---:|---:|---:|---:|---:|
"""
for name in controls:
    r=results[name]
    values=summary(r)[0] if name!='nop' else []
    report+='| '+name+' | '+str(sum(not c['passed'] for c in trials(r)))+'/36 | '+(' | '.join(f'{x:.7f}' for x in values) if values else '— | — | — | — | —')+' |\n'
report+="""
The table gives pooled measurements. The winning and upgraded controllers completed all trials, passed all eight structural checks and incurred no hard violations. Failed regimes below count any individual loss above its ceiling.

"""
for name in controls[:2]:
    report+=f"* **{name}** failed "+', '.join(sorted(failed(results[name])))+'.\n'
report+="""
### Binding continuous limits

The individual limit is checked on each trial in every regime. The rows below give the maximum across all 36 trials separately for each loss. Headroom equals 100 × (1 − measured / ceiling). Comparisons use full precision.

| Lock | Loss | Ceiling | Dev | Margin | Held out | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for i,lock in enumerate(['Pooled','Worst trial']):
    for j,(key,limit) in enumerate(limits[i].items()):
        line=f'| {lock} | {key} | {limit} |'
        for name in ['oracle1','fresh1']:
            val=summary(results[name])[i][j]
            margin=100*(1-val/limit)
            assert 15<=margin<=24,(key,name,margin)
            margins.append(margin)
            line+=f' {val:.8f} | {margin:.2f}% |'
        report+=line+'\n'
(a/'A-REPORT.md').write_text(report)
s=json.loads((a/'A-STATUS.json').read_text())
s.update(status='ready_for_b',round=1,wrong_controls_failed=5,
    strong_baseline_failed_regimes=len(failed(results[controls[1]])),
    r0_winner_round1_reward=0.0, r0_archive_replay_reward=1.0,
    oracle_rewards={n:results[n]['reward'] for n in oracles},
    headroom_pct=[round(min(margins),3),round(max(margins),3)],
    runtime_headroom=round(560/runtime,2), regimes=6, trials=36)
s['real_system_mechanisms']=s['real_system_mechanisms'][:4]+['posture and migration with inertial artifacts','effort-dependent assistance with bilateral activation crosstalk and unloading']
(a/'A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
