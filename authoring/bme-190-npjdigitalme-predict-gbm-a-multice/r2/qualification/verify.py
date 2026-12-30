from measure import *
import subprocess
a=r.parent
t=a.parents[1]/'tasks'/a.name
subprocess.run(['python3','-B',str(a/'audit2.py')],check=True)
subprocess.run(['python3','-B',str(r/'compare.py')],check=True)
def records(d):
    return [x for x in d['cases'] if x['name']!='peak_rss_budget']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles=['dev1','dev2','fresh1','fresh2']
cases={k:get(k) for k in controls+oracles}
all_margins=[]
hard=[]
for name,d in cases.items():
    oracle=name in oracles
    assert set(d['aggregates'])==set(cases['dev1']['aggregates'])
    for k,ag in d['aggregates'].items():
        assert ag['ceilings']==cases['dev1']['aggregates'][k]['ceilings']
        for metric,cap in ag['ceilings'].items():
            rows=[x['details']['metrics'][metric] for x in d['cases'] if x['details'].get('metrics') and (k=='Pooled' or x['family']=='regime_'+k.lower())]
            assert len(rows)==(160 if k=='Pooled' else 40)
            assert abs(sum(rows)/len(rows)-ag['means'][metric])<1e-10
    for case in d['cases']:
        e=case['details']
        if e.get('safeguards'):
            sf,ms=e['safeguards'],e['metrics']
            assert abs((sf['max_cov_err']/.045)**2 + (ms['target_displacement_mm']/.48)**2 + (ms['displacement_mm']/.40)**2 - sf['patient_risk']**2)<1e-10
    assert d['summary']['reward']==float(oracle)==float((r/name/'reward.txt').read_text())
    assert d['summary']['n_graded_pairs']==160 and d['counts']['total']==203
    assert 'Interface OK' in (r/name/'output.log').read_text()
    assert not any('trace' in c['details'] for c in d['cases'])
    assert sum(k.startswith('regime_') and not f['passed'] for k,f in d['families'].items())==(0 if oracle else 4)
    failed=[k for k,x in vals(d).items() if x<0]
    print(name,d['summary'],'missed',len(failed),'ceilings')
    if name in controls[:3]:
        for f in ('integrity_and_antibypass','evaluator_unit_tests','determinism_and_invariance'):
            assert d['families'][f]['passed']
    if not oracle:
        assert len(set(k for k,m in failed if k!='Pooled'))==4
        if name==controls[0]:assert len(failed)==25
        continue
    s=safeguards(d)
    all_margins.extend(vals(d).values())
    hard.extend(margin(s[k],k) for k in bounds)
    assert s['min_tet_ratio']>0 and s['mass_tot_err']<1e-9 and s['mass_bin_err']<1e-9
    assert s['cov_cons_err']<1e-7
assert records(cases['nop'])==records(cases['standalone_bypass'])
for run in ('dev','fresh'):
    a1,a2=cases[run+'1'],cases[run+'2']
    assert a1['aggregates']==a2['aggregates'] and records(a1)==records(a2)
ag=cases['dev1']['aggregates']
for m,c in ag['Pooled']['ceilings'].items():
    assert c<sum(v['ceilings'][m] for k,v in ag.items() if k!='Pooled')/4
assert len(all_margins)==100
time_max=max(cases[k]['summary']['elapsed_sec'] for k in oracles)
print('range',min(all_margins),max(all_margins),'hard',min(hard),max(hard),'runtime factors',600/time_max,585/time_max)
print('validation', (r/'validation/output.log').read_text().strip().splitlines()[-1])
assert (r/'validation/output.log').read_text().count('40 validated')==8
assert min(all_margins)>=15 and max(all_margins)<=24
assert min(hard)>=15 and max(hard)<=28
assert 600/time_max>=4
print('verified')
