from pathlib import Path
import ast, json, re
root = Path('../../../tasks')/Path('..').resolve().name
v=ast.parse((root/'tests/verifier.py').read_text())
def limits(name):
    return ast.literal_eval(next(i for i in v.body if isinstance(i,ast.Assign) and i.targets[0].id==name).value)
locks = {'pooled':limits('POOLED_LIMITS'),'max_regime':limits('REGIME_LIMITS')}
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
trials=['dev1','dev2','fresh1','fresh2']
all_results={}
for label in trials+controls:
    d=json.loads(Path(label+'.json').read_text())
    log=Path(label+'.log').read_text()
    wall=re.search(r'real\s+(\d+)m([\d.]+)s',log)
    d['wall']=60*int(wall.group(1))+float(wall.group(2))
    reward=float(re.search(r'\n([01]\.0)\n\d+\nFULL\n',log).group(1))
    assert reward==float(d['counts']['fail']==0)==float(label in trials)
    failed=sum(d['families'][k]['fail']>0 for k in d['regimes'])
    if label not in controls[-2:]:
        for regime,sites in d['checks']['site_details'].items():
            assert len(sites)==(6 if regime in ("clutter_anatomy_devices","compound_shift_overlap") else 3)
            for metric,ceiling in locks['max_regime'].items():
                val=sum(site[metric] for site in sites)/len(sites)
                assert abs(val-d['regimes'][regime][metric])<1e-12
                case=next(c for c in d['cases'] if c['name']==regime+'_'+metric.lower()+'_limit')
                assert case['pass']==(val<=ceiling)
        assert len(d['regimes'])==6 and d['counts']['total']==51
        assert d['families']['integrity_and_isolation']['fail']==d['families']['replay_and_resources']['fail']==0
        assert max(d['checks']['replay_max_abs_diff'].values())==0
        for k,p in locks['pooled'].items():
            vals=[row[k] for row in d['regimes'].values()]
            assert abs(sum(vals)/6-d['pooled'][k])<1e-10
            assert max(vals)==d['max_regime'][k]
            case=next(c for c in d['cases'] if c['name']=='pooled_'+k.lower()+'_limit')
            assert case['pass']==(d['pooled'][k]<=p)
        if label in controls: assert failed>=4
    else:
        assert 'complete the report branch' in d['checks']['error']
    if label in trials:
        margin = {scope:{k:100*(1-d[scope][k]/bound) for k,bound in lim.items()} for scope,lim in locks.items()}
        d['margin']=margin
        assert min(875/d['runtime_sec'],900/d['wall'])>=4
        for scope,values in margin.items():
            print(label,scope,*(f'{x:.3f}' for x in values.values()))
            assert min(values.values())>=15 and max(values.values())<=24
    print(label,reward,d['counts']['pass'],failed,d['runtime_sec'],d['wall'],d['memory_mib']['total'])
    all_results[label]=d
for a,b in zip(trials[::2],trials[1::2]):
    for k in ('pooled','regimes','max_regime','checks'):
        assert all_results[a][k]==all_results[b][k]
print('Repeated runs agree exactly')
