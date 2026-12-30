"""Check the release ledger, then generate the tables used by the private report."""
from pathlib import Path
import json, re, sys, subprocess
d = Path(__file__).resolve().parent
a = d.parent
root = a.parents[1]
task = root/'tasks'/a.name
subprocess.run(['sha256sum','--quiet','-c',str(d/'frozen.sha256')],cwd=task,check=True)
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=a/'a-controls/r0_winner',check=True)
seed = (d/'validation.seed').read_text().strip()
def read(name):
    p = d/name
    j = json.loads((p/'results.json').read_text())
    assert float((p/'reward.txt').read_text())==j['reward']
    return j
def values(j,key):
    return [c['metrics'][key] for c in j['cases'] if key in c.get('metrics',{})]
def wall(name):
    m=re.search(r'real\s+(\d+)m([\d.]+)s',(d/name/'run.log').read_text())
    return int(m[1])*60+float(m[2])
def fmt(v):
    return ' / '.join(f'{x:.6f}' if x is not None else '—' for x in v)
def failed(j):
    return sum(not c['passed'] for c in j['cases'] if c['name'].startswith('regime_'))
def check_replay():
    j=read('replay-replay')
    orig=next((root/'synth/harbor-jobs/bme-sol-bme-234-nucleicacids-con-r0-a1-1798638465').glob('*__koREJam/verifier/results.json'))
    x=json.loads(orig.read_text())
    assert j['reward']==1 and j['counts']==x['counts']
    assert j['cases'][:-1]==x['cases'][:-1] and j['cases'][-1]['passed']
check_replay()
names=['oracle-frozen','oracle-'+seed,'repeat-dev','repeat-fresh']
oracles = [read(n) for n in names]
times = [wall(n) for n in names]
assert max(times)<=150
for j in oracles:
    assert j['reward']==1 and j['counts']['pass']==39
for j,y in zip(oracles[:2],oracles[2:]):
    assert j['ordered_ids_sha256']==y['ordered_ids_sha256']
    assert j['cases'][:-1]==y['cases'][:-1]
hrs=[v for j in oracles for v in values(j,'headroom_pct')]
localslack=[100*(1-x/y) for j in oracles for vec,lim in zip(values(j,'scores'),values(j,'limits')) for x,y in zip(vec,lim)]
print('pooled and worst margins',min(hrs),max(hrs),'individual regime margins',min(localslack),max(localslack))
assert min(hrs)>=15 and max(hrs)<=24 and max(localslack)<=28
controls=['r0_winner','strong_competent_baseline','matched','decoupled_or_static','standalone_bypass','nop']
data={n:read(n+'-frozen') for n in controls}
for n,j in data.items():
    assert j['reward']==0 and j['counts']['total']==39
    if n in controls[:4]:
        assert j['families']['nanopore_panel_exactness']['pass']==4
        assert j['families']['contract_and_anti_bypass']['pass']==4
        assert failed(j)==4
    if n in controls[1:4]:
        assert j['families']['retention_invariants']['pass']==7
assert all(c['detail'].startswith('140 unbalanced') for c in data['r0_winner']['cases'] if c['family']=='retention_invariants' and not c['name'].startswith('balanced'))
report=(d/'narrative.md').read_text()
report+='\n## Measured release results\n\n'
report+=f'Frozen development seed 20261231 and validation seed {seed} used separate clean containers. The validation draw followed the task checksum freeze. A repeat of each suite reproduced every ordered ID and every numerical result. The timing below covers compilation of the independent reference and the full verifier.\n\n'
report+='| Run | Pass | Reward | Wall seconds | Timeout factor | Peak MiB |\n|---|---:|---:|---:|---:|---:|\n'
for n,j,t in zip(names,oracles,times):
    report+=f"| {n} | 39/39 | 1.0 | {t:.3f} | {600/t:.2f}× | {values(j,'peak_mib')[0]:.2f} |\n"
report+='\nHeadroom is 100 × (limit − measured) / limit. Memory and timeout are hard resource guards. The four scientific errors each have pooled and worst-regime bounds.\n\n'
report+='| Axis | Limit | Dev | Margin | Fresh | Margin |\n|---|---:|---:|---:|---:|---:|\n'
for c,e in zip(oracles[0]['cases'],oracles[1]['cases']):
    u,v=c.get('metrics',{}),e.get('metrics',{})
    if 'headroom_pct' in u:
        k='score' if 'score' in u else 'max_regime'
        report+=f"| {c['name']} | {u['limit']:.5f} | {u[k]:.7f} | {u['headroom_pct']:.2f}% | {v[k]:.7f} | {v['headroom_pct']:.2f}% |\n"
report+=f'\nAcross the 32 individual regime and block comparisons on the two seeds, margins range from {min(localslack):.2f}% to {max(localslack):.2f}%.\n\n'
report+='| Control | Pass | Pooled errors in block order | Regimes missed | Reward |\n|---|---:|---|---:|---:|\n'
for n,j in data.items():
    score=values(j,'score')
    report+=f"| {n} | {j['counts']['pass']}/39 | {fmt(score) if None not in score else 'No integrated output'} | {str(failed(j))+'/4' if None not in score else '—'} | 0.0 |\n"
report+='\n| Regime | Dev oracle | Fresh oracle | Strong baseline |\n|---|---|---|---|\n'
for c,e,b in zip(oracles[0]['cases'],oracles[1]['cases'],data[controls[1]]['cases']):
    if c['name'].startswith('regime_'):
        report+='| '+c['name'][7:]+' | '+' | '.join(fmt(v['metrics']['scores']) for v in [c,e,b])+' |\n'
report+='\n## Evidence and reproduction\n\n'
report+='Build the task environment with tag `bmebench-a-'+a.name+':r1`. The private `trial MODE SEED NEW_DIRECTORY` script runs a clean, network-disabled, two-CPU container with all four thread limits. Use `oracle` or a control directory name as MODE. Use `frozen` or the numerical validation seed. Use `trial replay replay NEW_DIRECTORY` for the archived winner on the old task. The separate `bash r1/check` runs the scalar score cross-check. Remove only the stated image after the run.\n\n'
report+='Release evidence is in `r1/` under the four run names above, each control name with suffix `-frozen`, and `replay-replay`. Each contains results.json, reward.txt and run.log. The task manifest is `r1/frozen.sha256`. The private `r1/summary.py` checks the archive replay, repeatability, headroom, runtime and negative controls before writing this report and status. Pilot logs use provisional thresholds and are excluded from these results. The older B and C reports describe Round 0. Independent Round 1 review remains pending.\n'
(a/'A-REPORT.md').write_text(report)
status=json.loads((a/'r0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,oracle_rewards=[1.0]*4,development_seed=20261231,validation_seed=int(seed),control_rewards={n:j['reward'] for n,j in data.items()},headroom_pct=[round(min(hrs),3),round(max(hrs),3)],runtime_factor_min=round(600/max(times),3),ordered_ids_sha256=[j['ordered_ids_sha256'] for j in oracles[:2]])
status['real_system_mechanisms']+=['irreversible three-capacity retention with exact initial and held-out read marginals','first-repeat stopped and uninterrupted trajectory replay']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
