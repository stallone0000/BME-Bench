from summary import data
from recheck import verify_metrics,verify_snapshots
from pathlib import Path
import json,csv,re
def get(n):
    return data(n+'.log')
def reward(n):
    return float(re.search(r'^reward ([01]\.0)$',Path(n+'.log').read_text(),re.M)[1])
def failures(d):
    return [r for r,m in d['metrics'].items() if r!='Pooled' and any(not v['passed'] for v in m.values())]
def check(n,expected):
    d=get(n)
    assert reward(n)==expected and (d['counts']['fail']==0)==bool(expected),n
    if n!='nop':
        assert d['counts']['total']==80 and len(d['metrics'])==11,n
        assert all(c['passed'] for c in d['cases'] if c['family'] in ('integrity_and_interface','physical_invariants','pooled_and_resource_budgets') and not c['id'].startswith('sla:'))
    return d
assert data('trial.json')['metrics']==check('replay',1)['metrics']
oracles=['development-1','development-2','confirmation-1','confirmation-2']
controls=['r1_winner','strong_competent_baseline','continuous','decoupled_or_static','standalone_bypass','nop']
runs={n:check(n,1) for n in oracles}
for n in controls: runs[n]=check(n,0)
final,before=verify_snapshots()
for n,d in runs.items():
    if n!='nop':
        verify_metrics(d,final,before)
assert len(failures(runs[controls[1]]))>=4
assert all(runs['r1_winner']['families'][k]['passed'] for k in ['integrity_and_interface','physical_invariants','causality_and_interventions'])
assert runs['standalone_bypass']['families']['causality_and_interventions']['fail']==1
assert runs['development-1']['metrics']==runs['development-2']['metrics']
assert runs['confirmation-1']['metrics']==runs['confirmation-2']['metrics']
binding=[]
validation=[]
exceptions=[]
metrics=runs['development-1']['metrics']
for name,d in runs.items():
    vals=' | '.join(f"{x['value']:.3f}" for x in d['metrics'].get('Pooled',{}).values()) or ' | '.join(['—']*6)
    res=d['resources']
    print(f"| {name} | {reward(name)} | {d['counts']['pass']}/{d['counts']['total']} | {len(failures(d)) if d['metrics'] else '—'} | {vals} | {res['elapsed_sec']:.2f} | {res.get('combined_peak_rss_mib',0):.1f} |")
with open('metrics.csv','w') as f:
    out=csv.writer(f)
    out.writerow(['subset','metric','limit','dev_margin_pct','validation1_margin_pct','worst_population_margin_pct']+list(runs)[:-1])
    for row,axes in metrics.items():
        for k,v in axes.items():
            arr=[d['metrics'][row][k] for d in list(runs.values())[:-1]]
            assert all(a['limit']==v['limit'] for name,a in zip(runs,arr) if name!='r1_winner')
            margins=[arr[i]['headroom_pct'] for i in (0,2)]
            binding.append(min(margins))
            validation.append(margins[1])
            out.writerow([row,k,v['limit'],*margins,binding[-1]]+[a['value'] for a in arr])
for n in oracles:
    m=[(v['headroom_pct'],r,k) for r,axes in runs[n]['metrics'].items() for k,v in axes.items()]
    print(n,min(m),max(m))
    assert len(m)==66 and runs[n]['resources']['elapsed_sec']<=1170/4
    if n.endswith('-1'):
        exceptions.extend((n,r,k,h) for h,r,k in m if not 15<=h<=24)
print('Worst measured population for each ceiling',min(binding),max(binding))
print('Independent validation',min(validation),max(validation))
print('Individual population margins outside 15–24%',exceptions)
assert 15<=min(binding)<=max(binding)<=24
assert all(h<=28 for _,_,_,h in exceptions)
assert not exceptions,exceptions
assert all(runs[n]['counts']['pass']==80 for n in oracles)
assert [c['id'] for c in runs['standalone_bypass']['cases'] if not c['passed']]==['intervention:zero_readout']
assert all(c['passed'] for c in runs['r1_winner']['cases'] if not c['id'].startswith('sla:'))
