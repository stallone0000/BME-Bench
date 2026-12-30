"""Audit frozen results and generate the private handoff."""
import json, re, subprocess
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
r=a/'r1'
def load(name):
    return json.loads((r/(name+'.json')).read_text())
def log(name):
    return (r/(name+'.log')).read_text()
def scores(name):
    return [z for z in load(name)['cases'] if 'ceiling' in z]
def margin(z):
    return 100*(1-z['value']/z['ceiling'])
def failed(name):
    return [f for f,v in load(name)['families'].items() if re.fullmatch('R[1-4]',f) and v['fail']]
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs=['dev1','dev2','unseen1','unseen2']
contract=(t/'environment/CONTRACT.md').read_text()
limits=[float(c) for line in contract.splitlines() if re.match(r'^\| (Pooled|R\d) ',line) for c in line.split('|')[2:-1]]
assert len(limits)==25
subprocess.run(['sha256sum','-c',str(r/'frozen.sha256')],cwd=t,check=True)
subprocess.run(['python3',str(a/'handoff.py')],check=True)
trial=Path(json.loads((a/'HARBOR-SOL62M-R0.json').read_text())['attempts'][0]['trial_dir'])
assert load('replay')['cases'][5:]==json.loads((trial/'verifier/results.json').read_text())['cases'][5:]
assert load('replay')['counts']==dict(total=72,**{'pass':72},fail=0)
for name in runs+controls:
    d=load(name)
    assert ('reward=1.0' if name in runs else 'reward=0.0') in log(name)
    assert all(c['passed'] for c in d['cases'][:7])
    assert [z['ceiling'] for z in scores(name)]==limits
    assert all(z['passed']==(z['value']<=z['ceiling']) for z in scores(name))
    if name in runs:
        assert d['counts']['fail']==0 and d['meta']['total_sec']<150 and d['meta']['worker_sec']<120
        lo,hi=min(map(margin,scores(name))),max(map(margin,scores(name)))
        print(name,lo,hi)
        assert 15<=lo<=hi<=24
    else:
        assert len(failed(name))==4
assert scores('dev1')==scores('dev2') and scores('unseen1')==scores('unseen2')
assert scores('dev1')!=scores('unseen1')
assert load('r0_winner')['counts']['fail']==25
seed=re.search(r'seed=(\d+)L; if',(a/'full.sh').read_text())[1]
for n in ['unseen1','unseen2']:
    assert (r/(n+'.R')).read_text()==(t/'tests/gen_suite.R').read_text().replace('75321641L',seed+'L')
lines=[(r/'overview.md').read_text(),(r/'calibration.md').read_text()]
lines+=['## Frozen accuracy checks','',
'Margins equal 100 × (1 − loss / ceiling). All 25 checks use full precision. Rounding here is for display only.','',
'| Scope | Loss | Ceiling | Dev | Margin | Fresh | Margin |','|---|---|---:|---:|---:|---:|---:|']
for x,y in zip(scores('dev1'),scores('unseen1')):
    scope,metric=x['name'].split('_',1)
    lines.append(f"| {scope} | {metric.replace('_',' ')} | {x['ceiling']} | {x['value']:.6f} | {margin(x):.2f}% | {y['value']:.6f} | {margin(y):.2f}% |")
lines+=['','## Docker evidence','',
'Each fresh container passed all 12 boundary checks and 4,000 scored interface checks. The two repetitions of each reference suite have identical full-precision scores. Time covers generation, worker startup and execution, independent regeneration, eligibility replay, and grading. Peak container memory includes installation and smoke.','',
'| Run | Reward | Checks passed | Worker s | Worker peak MiB | Total s | 600 s / total | Container peak MiB |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for n in runs+controls:
    m=load(n)['meta']
    peak=int(re.search(r'^peak=(\d+)',log(n),re.M)[1])/2**20
    lines.append(f"| {n} | {float(n in runs)} | {load(n)['counts']['pass']}/32 | {m['worker_sec']} | {m['worker_peak_rss_mib']} | {m['total_sec']} | {600/m['total_sec']:.2f}× | {peak:.1f} |")
lines+=['','| Control | Ancestry | Indirect | Direct | Cross-lag | Propagation | Failed regimes |',
'|---|---:|---:|---:|---:|---:|---|']
for n in controls:
    lines.append('| '+n+' | '+' | '.join(f"{z['value']:.5f}" for z in scores(n)[:5])+' | '+', '.join(failed(n))+' |')
lines+=['','The previous winner fails all 25 accuracy gates, including the instantaneous graph and coefficient checks alone. The strong baseline clears the pooled graph and direct checks but fails cross-lag recovery in every regime. All failures are quantitative. No control needed an exception, integrity failure or timeout.','',(r/'reproduce.md').read_text()]
(a/'A-REPORT.md').write_text('\n'.join(lines))
s=json.loads((a/'r0/A-STATUS.json').read_text())
head=[margin(z) for n in runs for z in scores(n)]
s.update(status='ready_for_b',round=1,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failed(controls[1])),r0_winner_reward=0.0,r0_replay_reward=1.0,regimes=4,systems_per_regime=1000,oracle_rewards=[1.0]*4,dev_seed=75321641,validation_seed=int(seed),headroom_pct=[round(min(head),3),round(max(head),3)],min_runtime_factor=round(600/max(load(n)['meta']['total_sec'] for n in runs),3),evidence='r1/',real_system_mechanisms=['paired prior and current molecular assays with target gains','order-dependent blanket refresh and guarded conditional tests','instantaneous DAG coupled to sparse delayed feedback over switched conditions'])
(a/'A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
