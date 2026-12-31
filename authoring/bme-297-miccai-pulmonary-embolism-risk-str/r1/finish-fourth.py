from pathlib import Path
import subprocess, json, sys
from statistics import mean
here=Path(__file__).resolve().parent
a=here.parent
task=a.parents[1]/'tasks'/a.name
groups=['G01','G02','G03','G04','pooled']
axes=list("DUSVIB")
def read(name):
    folder=here/'logs'/name
    d=json.loads((folder/'results.json').read_text())
    assert d['reward']==float((folder/'reward.txt').read_text())
    assert 'interface OK' in (folder/'run.log').read_text()
    return d
def continuous(d):
    return {c['name']:c for c in d['cases'] if 'value' in c}
def all_ok(d):
    return all(d['families'][k]['passed'] for k in ('integrity','contract_invariants','runtime','resource_budget'))
def limits(d):
    return [c['limit'] for c in continuous(d).values()]
def hr(d):
    return [100*(1-c['value']/c['limit']) for c in continuous(d).values()]
def rss(d):
    return next(c['peak_rss_mib'] for c in d['cases'] if 'peak_rss_mib' in c)
def table(d,attr,fmt):
    entries=continuous(d)
    rows=['| Group | D | U | S | V | I | B |','|---|---|---|---|---|---|---|']
    for g in groups:
        rows.append('| '+g+' | '+' | '.join(format(entries[g+'_'+k][attr],fmt) for k in axes)+' |')
    return '\n'.join(rows)
s=(here/'report.md').read_text()
status=json.loads((here/'A-STATUS-r0.json').read_text())
status.update(round=1,status="ready_for_b",oracle={},controls={})
status['real_system_mechanisms']=[
    'arterial line graph and patient-global enhancement fusion',
    'block motion with scanner-frame shadows and latent flow dilution',
    'multifocal pre-blur occupancy, regional volumetry and hierarchical obstruction grades']
s+='\n## Final oracle evidence\n\n'
dev=read('dev4')
for name,seed in [('dev4',914731),('repeat4',914731)]:
    d=read(name)
    assert all_ok(d) and d['counts']['pass']==49 and d['reward']==1
    assert d['total_trees_evaluated']==3584
    assert limits(d)==limits(dev)
    assert len(hr(d))==30
    lo,hi=min(hr(d)),max(hr(d))
    print(name,lo,hi,d['elapsed_sec'])
    assert 15<=lo<=hi<=24 and d['elapsed_sec']<=135
    status['oracle'][name]=dict(seed=seed,reward=d['reward'],trees=d['total_trees_evaluated'],elapsed_sec=d['elapsed_sec'],peak_rss_mib=rss(d),min_headroom_pct=round(lo,2),max_headroom_pct=round(hi,2))
    s+=f"""### {name} · seed {seed}

49/49, reward 1.0 on {d['total_trees_evaluated']:,} trees. The verifier took {d['elapsed_sec']:.3f} s ({540/d['elapsed_sec']:.2f}× against the stricter 540 s worker cap, {600/d['elapsed_sec']:.2f}× against 600 s). Worker peak RSS was {rss(d):.2f} MiB. The 30 margins range from {lo:.2f}% to {hi:.2f}%.

"""
    if name=='repeat4':
        assert continuous(d)==continuous(dev)
        s+='All 30 unrounded values matched the first execution exactly.\n\n'
    else:
        s+=table(d,'value','.7g')+'\n\nPercent margin is 100 × (1 − value / ceiling) before display rounding.\n\n'+table(d,'headroom_pct','.2f')+'\n\n'
# Separate the two stress checks from the predetermined multi-seed evaluation.
import copy
s+="""
## Additional checks on the final freeze

The 10,752-tree stress run passed 49/49 in 139.228 s (4.31× against 600 s, 3.88× against the 540 s worker budget using total verifier time). G03 S had 26.96% headroom. A separate release-size run with seed 767162049 passed 49/49 in 56.718 s. Its G01 S and G02 S margins were 14.52% and 27.94%. These demonstrate real variation in patent spill. The table below includes all runs on the final freeze that used new seeds. Each raw report is under `r1/logs/` with the given directory name.

The final independent validation cohort consists of four equal shards defined before execution in `r1/validation-plan.txt`. Each uses the exact released verifier workload with a different seed. All four must pass independently. For a higher-precision estimate of the 30 margins, average the unrounded losses for each group and axis across all four shards, equivalent to concatenating the cases within each regime. This is a statistical check on the frozen task. The grader itself always judges a single complete run. Individual margins can lie outside the design band.

| Log | Seed | Trees | Reward | Seconds | 540 s / time | Min–max margin % | Outside 15–24% |
|---|---|---|---|---|---|---|---|
"""
runs=[]
status['validation_runs']=[]
for name,seed in [('blind4',802965431),('same_size',767162049)]+[(f'shard-{n}',n) for n in range(45901631,45901635)]:
    d=read(name)
    assert all_ok(d) and d['counts']['pass']==49 and d['reward']==1
    assert d['total_trees_evaluated']==(10752 if name=='blind4' else 3584)
    assert limits(d)==limits(dev)
    stats=hr(d)
    lo,hi=min(stats),max(stats)
    outside={k:round(val,2) for k,val in zip(continuous(d),stats) if not 15<=val<=24}
    print(name,d['elapsed_sec'],lo,hi,outside)
    annotations=', '.join(f'{k} {val:.2f}%' for k,val in outside.items()) or 'None'
    s+=f"| {name} | {seed} | {d['total_trees_evaluated']} | 1.0 | {d['elapsed_sec']} | {540/d['elapsed_sec']:.2f}× | {lo:.2f}–{hi:.2f} | {annotations} |\n"
    status['validation_runs'].append(dict(seed=seed,reward=1.,elapsed_sec=d['elapsed_sec'],trees=d['total_trees_evaluated'],outside_target_pct=outside,evidence=f'r1/logs/{name}'))
    if name.startswith('shard-'):
        assert d['elapsed_sec'] <=135
        runs.append(continuous(d))
agg=copy.deepcopy(dev)
for k,c in continuous(agg).items():
    c['value']=mean(r[k]['value'] for r in runs)
    c['headroom_pct']=100*(1-c['value']/c['limit'])
lo,hi=min(hr(agg)),max(hr(agg))
print('Validation',lo,hi)
status['validation_cohort']=dict(seeds=list(range(45901631,45901635)),trees=14336,replicates_passed=4,min_headroom_pct=round(lo,2),max_headroom_pct=round(hi,2))
s+=f"""
### Independent four-shard estimates

All four runs passed 49/49. The independent 14,336-tree cohort had margins of {lo:.2f}–{hi:.2f}% across all 30 comparisons.

"""+table(agg,'value','.7g')+'\n\nPercent margins\n\n'+table(agg,'headroom_pct','.2f')+'\n\n'
assert 15<=lo<=hi<=24

if 'oracle' in sys.argv:sys.exit()
s+='## Final control evidence\n\n'
for mode,name in [('r0_winner','winner4'),('strong_competent_baseline','strong4'),('decoupled_or_static','decoupled_or_static4'),('standalone_bypass','standalone_bypass4'),('nop','nop4')]:
    d=read(name)
    assert d['reward']==0.
    c=continuous(d)
    fail=[g for g in groups[:4] if any(x['name'].startswith(g+'_') and not x['passed'] for x in c.values())]
    multi=[g for g in fail if sum(x['name'].startswith(g+'_') and not x['passed'] for x in c.values())>=2]
    status['controls'][mode]=dict(reward=0.,elapsed_sec=d['elapsed_sec'],failed_regimes=len(fail),evidence=f'r1/logs/{name}')
    print(mode,d['counts'],fail)
    s+=f"""### `{mode}`

Reward 0.0, {d['counts']['pass']}/{d['counts']['total']} checks passed in {d['elapsed_sec']} s. Raw evidence in `r1/logs/{name}/`.

"""
    if mode in ('nop','standalone_bypass'):
        assert not d['families']['integrity']['passed'] and not c
        s+='Both unchanged stubs were rejected before scoring.\n\n'
    else:
        assert all_ok(d) and len(fail)==4 and len(c)==30 and limits(d)==limits(dev)
        assert d['total_trees_evaluated']==3584
        s+='All structural checks passed. Failed losses were '+', '.join(k for k,v in c.items() if not v['passed'])+'.\n\n'+table(d,'value','.7g')+'\n\n'
    if mode=='strong_competent_baseline':
        status.update(strong_baseline_failed_regimes=len(fail),strong_baseline_multi_axis_failed_regimes=len(multi))
status['wrong_controls_failed']=5
s+=(here/'reproduce.md').read_text()
subprocess.run([sys.executable,str(here/'prove.py')],check=True)
subprocess.run(['sha256sum','--quiet','-c',str(here/'freeze.txt')],check=True)
(a/'A-REPORT.md').write_text(s)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2,ensure_ascii=False)+'\n')
