from pathlib import Path
import json, subprocess, hashlib, re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
logs=a/'logs/r2'
oracle=['dev-oracle','fresh-oracle','dev-repeat-oracle','fresh-repeat-oracle']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
subprocess.run(['sha256sum','--quiet','-c',logs/'frozen.sha256'],cwd=t,check=True)
contract=(t/'environment/CONTRACT.md').read_text()
axes=['voltage','latent','relation','power','clock','contact']
pops=['mobile','frontal','sparse','traction','pooled']
data={}
hrs=[]
times=[]
for name in oracle+['dev-'+c for c in controls]:
    base=logs/name
    d=json.loads((base/'results.json').read_text())
    assert float((base/'reward.txt').read_text()) == d['reward'] == float(name in oracle)
    assert d['counts']['total']==61 and d['counts']['fail']==sum(not x['passed'] for x in d['cases'])
    assert len(d['families'])==8
    for pop in pops:
        row=next(line for line in contract.splitlines() if line.startswith('| '+pop+' |'))
        assert [float(v) for v in row.split('|')[2:-1]]==[d['ceilings'][pop][x] for x in axes]
    if name in oracle:
        assert d['counts']['pass']==61
        assert 'Interface OK' in (base/'log').read_text()
        if 'repeat' in name:
            prev=data[name.replace('-repeat','')]
            assert d['metrics']==prev['metrics']
            assert d['cases'][:-2]==prev['cases'][:-2]
        hrs.extend(x['metrics']['headroom_pct'] for x in d['cases'] if 'metrics' in x)
        times.append(int(re.search(r'^elapsed (\d+)$',(base/'log').read_text(),re.M)[1]))
    elif name!='dev-nop':
        assert d['families']['F3_contract_invariants_and_causality']['fail']==0
        assert all('incomplete' not in v for v in d['metrics'].values())
        assert all(x['passed'] for x in d['cases'][-2:])
        if name in ['dev-r1_winner','dev-strong_competent_baseline']:
            assert all(d['families'][f'F{i}_regime_{r}']['fail']>0 for i,r in enumerate(pops[:-1],4))
    data[name]=d
assert len(hrs)==120 and min(hrs)>=15 and max(hrs)<=24
assert max(times)<=150 and max(data[n]['resource']['elapsed_sec'] for n in oracle)<=145
src=(t/'tests/workloads.py').read_text()
fresh=(a/'fresh-r2/workloads.py').read_text()
seed=re.search(r'MASTER_SEED = (\d+)',fresh)[1]
assert seed!='184031295' and src.replace('184031295',seed)==fresh
for f in (t/'tests').rglob('*'):
    if f.is_file() and f.name!='workloads.py': assert f.read_bytes()==(a/'fresh-r2'/f.relative_to(t/'tests')).read_bytes()
report=(a/'report-intro-r2.md').read_text()
report+=f"""
## Frozen verification

Development seed 184031295 and fresh validation seed {seed} differ only in the seed assignment. Replays reproduced all unrounded population scores and every non-resource check. The strictest headroom was {min(hrs):.3f}% and the largest was {max(hrs):.3f}%, using 100 × (1 − value / ceiling). The slowest complete verification took {max(times)} seconds including interpreter startup, giving {600/max(times):.2f}× margin on the 600 s external timeout.

| Run | Reward | Checks | Main seconds | Shell seconds | Peak RSS MiB | Failed performance cells |
|---|---:|---:|---:|---:|---:|---:|
"""
for name,d in data.items():
    r=d['resource']
    elapsed=re.search(r'^elapsed (\d+)$',(logs/name/'log').read_text(),re.M)[1]
    failed=sum(not x['passed'] for x in d['cases'] if 'metrics' in x)
    if name=='dev-nop': failed='incomplete'
    report+=f"| {name} | {d['reward']} | {d['counts']['pass']}/61 | {r['elapsed_sec']} | {elapsed} | {r['peak_rss_mib']} | {failed} |\n"
report+="""
### Oracle values and headroom

Each cell gives the score and percentage headroom. The contract holds the exact ceilings.

| Run | Population | Voltage | Latent | Relation | Power | Clock | Contact |
|---|---|---:|---:|---:|---:|---:|---:|
"""
for name in oracle[:2]:
    d=data[name]
    for pop in pops:
        report+=f'| {name} | {pop} |'
        for axis in axes:
            val=d['metrics'][pop][axis]
            report+=f" {val:.5f} ({100*(1-val/d['ceilings'][pop][axis]):.2f}%) |"
        report+='\n'
report+="""
### Failure localization

| Control | Population | Failed axes | Clock | Contact |
|---|---|---|---:|---:|
"""
for control in controls[:-1]:
    d=data['dev-'+control]
    for pop in pops:
        failed=[ax for ax in axes if d['metrics'][pop][ax]>d['ceilings'][pop][ax]]
        report+=f"| {control} | {pop} | {', '.join(failed) or 'none'} | {d['metrics'][pop]['clock']:.5f} | {d['metrics'][pop]['contact']:.5f} |\n"
for control in controls:
    d=data['dev-'+control]
    failures=[x['name'] for x in d['cases'] if not x['passed'] and 'metrics' not in x]
    if control=='nop': failures=['unimplemented extension methods, populations incomplete']
    if failures: report+=f"\nOther failures for {control} include {', '.join(failures)}.\n"
(a/'A-REPORT.md').write_text(report)
state=json.loads((a/'A-STATUS.r1.json').read_text())
state.pop('r0_winner_reward')
state.update(round=2,status='ready_for_b',recordings_per_suite=192,oracle_headroom_pct=[round(min(hrs),4),round(max(hrs),4)],runtime_margin_min=round(600/max(times),3),r1_winner_reward=0.0,evidence='logs/r2',dev_seed=184031295,validation_seed=int(seed),control_rewards={c:data['dev-'+c]['reward'] for c in controls},oracle_rewards=[data[n]['reward'] for n in oracle],real_system_mechanisms=['Adaptive bipolar montage with hidden contact-dependent routing','Censored differential readout and route-dependent electrode memory','Moving spherical cap, cable traction and persistent line pickup','Causal packet ensembles, masked encoder features, spectral relations, power and diagnostic uncertainty'])
(a/'A-STATUS.json').write_text(json.dumps(state,indent=2)+'\n')
print('Verified',min(hrs),max(hrs),times)
