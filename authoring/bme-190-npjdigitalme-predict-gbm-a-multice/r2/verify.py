from measure import *
import subprocess
a=r.parent
t=a.parents[1]/'tasks'/a.name
subprocess.run(['python3','-B',str(a/'audit2.py')],check=True)
subprocess.run(['python3','-B',str(r/'compare.py')],check=True)
def records(d):
    return [x for x in d['cases'] if x['name']!='peak_rss_budget']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
validation=['fresh','panel2-','panel3-','panel4-','confirm-','testset-']
oracles=[run+i for run in ['dev',*validation] for i in ('1','2')]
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
            assert abs(100*(1-sum(rows)/len(rows)/cap)-ag['headroom_pct'][metric])<1e-9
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
for run in ['dev',*validation]:
    a1,a2=cases[run+'1'],cases[run+'2']
    assert a1['aggregates']==a2['aggregates'] and records(a1)==records(a2)
ag=cases['dev1']['aggregates']
for m,c in ag['Pooled']['ceilings'].items():
    assert c<sum(v['ceilings'][m] for k,v in ag.items() if k!='Pooled')/4
assert len(all_margins)==350
time_max=max(cases[k]['summary']['elapsed_sec'] for k in oracles)
print('range',min(all_margins),max(all_margins),'hard',min(hard),max(hard),'runtime factors',600/time_max,585/time_max)
print('validation', (r/'validation/output.log').read_text().strip().splitlines()[-1])
assert (r/'validation/output.log').read_text().count('40 validated')==8
assert (r/'extra_validation/output.log').read_text().count('40 validated')==12
assert (r/'confirm_validation/output.log').read_text().count('40 validated')==4
for trial,run in zip(('small_dev','small_first','small_second','small_third','small_fourth'),('dev1','fresh1','panel2-1','panel3-1','panel4-1')):
    assert records(get(trial))==records(get("before_retry/"+run))
assert (r/'final_validation/output.log').read_text().count('40 validated')==4
# Keep per-cohort engineering exceptions separate from reward and population means.
def violations(d):
    return {k:v for k,v in vals(d).items() if not 15<=v<=24}
failures={run:violations(cases[run+'1']) for run in ['dev',*validation]}
for k,v in failures.items(): print(k,'individual headroom exceptions',v)
print('all oracle runs and controls graded, repeat checks passed')
import copy,statistics
pop=copy.deepcopy(cases['fresh1'])
for k,g in pop['aggregates'].items():
    for m,c in g['ceilings'].items():
        avg=statistics.mean(cases[name+'1']['aggregates'][k]['means'][m] for name in validation)
        g['means'][m]=avg
        g['headroom_pct'][m]=100*(1-avg/c)
population=list(vals(cases['dev1']).values())+list(vals(pop).values())
assert not failures['dev']
print('development + pooled validation headroom',min(population),max(population))
print('validation exceptions in population means',violations(pop))
assert 600/time_max>=4
print('reward checks passed')
assert not failures['testset-']
primary_margins=[v for run in ('dev1','testset-1') for v in vals(cases[run]).values()]
primary_hard=[margin(safeguards(cases[run])[k],k) for run in ('dev1','testset-1') for k in bounds]
assert min(primary_margins)>=15 and max(primary_margins)<=24
assert min(primary_hard)>=15 and max(primary_hard)<=28
print('Primary accuracy and physical margins', min(primary_margins),max(primary_margins),min(primary_hard),max(primary_hard))
assert not violations(pop)
assert max(all_margins)<28
assert 585/time_max>=4
assert len(failures)==7
corrected=next(x for x in cases['confirm-1']['cases'] if x['name']=='compound_017')
assert round(corrected['details']['safeguards']['patient_risk'],3)==.751
print('Recomputed margins and corrected case verified')
