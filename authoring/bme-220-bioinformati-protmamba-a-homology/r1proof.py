"""Validate final Docker receipts. Run from the authoring directory."""
from pathlib import Path
import hashlib, json, subprocess
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
out=a/'r1'
subprocess.run(['sha256sum','--quiet','-c',str(out/'frozen.sha256')],cwd=task,check=True)
winner=a/'a-controls/r0_winner'
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=winner,check=True)
assert hashlib.sha256((winner/'core/archive.cpp').read_bytes()).hexdigest()=='923627c6015ec56c17955fc000cbafe9aca56fad94bd8549036a6e5cf9cdd275'
def load(name,reward):
    path=out/name
    d=json.loads((path/'results.json').read_text())
    assert float((path/'reward.txt').read_text())==reward, name
    assert d['counts']['total']==(39 if name=='r0-replay' else 40)
    assert (d['counts']['fail']==0)==bool(reward)
    assert d['resources']['wall_sec']<=580
    return d

old=load('r0-replay',1)
def untimed(m):
    return {name:{k:x for k,x in row.items() if k!='elapsed_sec'} for name,row in m['per_family'].items()}
original=a.parents[1]/'synth/harbor-jobs/bme-sol-bme-220-bioinformati-pro-r0-a1-1798629351/bme-220-bioinformati-protmamba-a__p3uozDb/verifier/results.json'
if original.exists():
    origin=json.loads(original.read_text())['suite_metrics']
    assert untimed(origin)==untimed(old['suite_metrics'])
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','integer_only','adaptive_two','horizon_two']
wrong={c:load(c,0) for c in controls}
for name in ['r0_winner','strong_competent_baseline','adaptive_two','integer_only','horizon_two']:
    d=wrong[name]
    assert d['suite_metrics']['scored_families_completed']==12
    assert len([k for k,v in d['families'].items() if k.startswith('regime_') and v['fail']>0])==4
    assert not d['families']['frozen_integrity_and_interface']['fail']
    print(name,d['counts'])
assert not wrong['strong_competent_baseline']['families']['anti_bypass_integration']['fail']
assert wrong['standalone_bypass']['families']['anti_bypass_integration']['fail']
recheck=load('recheck',1)
assert (task/'solution/solve.sh').read_bytes()==(a/'a-controls/horizon_two/solve.sh').read_bytes()
assert (task/'solution/kernel.cpp').read_text().replace(
    'for(int t=n-1;t>0;t--) suffix[t-1]=backward(suffix[t],data[t],w[t]);',
    '''for(int t=0;t<n;t++){
        Matrix h{};
        for(int u=std::min(t+2,n-1);u>t;u--) h=backward(h,data[u],w[u]);
        suffix[t]=h;
    }''')==(a/'a-controls/horizon_two/kernel.cpp').read_text()
suites=['revised','unseen']
oracle={name:[load(name+'-'+str(i),1) for i in (1,2)] for name in suites}
times=[d['resources']['wall_sec'] for runs in oracle.values() for d in runs]
peak=max(d['resources']['peak_rss_mib'] for runs in oracle.values() for d in runs)
assert 580/max(times)>=4
head={}
digests=set()
for name,(d,rep) in oracle.items():
    if name!='revised':
        text=(task/'tests/verify_hidden.py').read_text()
        assert text.replace('731670113',(out/(name+'.seed')).read_text().strip())==(out/('tests-'+name)/'verify_hidden.py').read_text()
    m=d['suite_metrics']
    assert untimed(m)==untimed(rep['suite_metrics'])
    digests.update(val['sha256'] for val in m['per_family'].values())
    keys=list(m['means'])
    worst={k:max(row[k] for row in m['per_family'].values()) for k in keys}
    def h(values,limits):
        return {k:100*(1-values[k]/v) for k,v in limits.items()}
    head[name]={'pooled':h(m['means'],m['ceilings']),'worst':h(worst,m['family_ceilings']),'peak':{'max':100*(1-m['max_abs_E_overall']/m['excursion_ceiling'])}}
    for kind,values in head[name].items():
        for k,x in values.items():
            assert 15<=x<=24,(name,kind,k,x)
    for regime,values in m['worst_by_regime'].items():
        for k,x in h(values,m['family_ceilings']).items():
            assert 15<=x<=24,(name,regime,k,x)
    print(name,head[name])
assert len(digests)==24
assert recheck['suite_metrics']['scored_families_completed']==12
for c in ['strong_competent_baseline','adaptive_two','horizon_two']:
    m=wrong[c]['suite_metrics']
    assert [k for k,x in m['means'].items() if x>m['ceilings'][k]]==['switch']
    assert m['max_abs_E_overall']<=m['excursion_ceiling']
    assert all(row['switch']>m['family_ceilings']['switch'] for row in m['worst_by_regime'].values())
baseline=wrong['strong_competent_baseline']['suite_metrics']
assert all(row['switch']>baseline['family_ceilings']['switch'] for row in baseline['per_family'].values())
assert len([k for k,x in wrong['r0_winner']['suite_metrics']['means'].items() if x>m['ceilings'][k]])==5
assert '27 independent scalar comparisons passed' in (out/'scalar.log').read_text()
print('All dual locks, archive hashes, controls, runtime and headroom checks passed')
