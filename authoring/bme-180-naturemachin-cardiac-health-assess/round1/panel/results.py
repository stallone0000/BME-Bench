"""Read unrounded final grader JSON and check reporting against the contract."""
import json, pathlib, csv, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
A=ROOT.parent
T=A.parents[1]/'tasks'/A.name
contract=(T/'environment/CONTRACT.md').read_text()
limits=[[float(s) for s in row.split('|')[2:-1]] for row in contract.split('| Subset |')[1].splitlines() if row.startswith('| ')][:11]
labels=['I_V2','II_V2','I_II','V2_V5','rotation','motion','loss','gradual','moderate','brisk','pooled']
axes=['wave','slope','excursion','ST','T','outage']
keys=[(f,k) for f in labels for k in axes]
bounds=dict(zip(keys,[x for row in limits for x in row]))
def load(name):
    text=(ROOT/(name+'.log')).read_text()
    result=json.JSONDecoder().raw_decode(text[text.index('{\n'):])[0]
    reward=float(text.split('reward ')[-1].splitlines()[0])
    assert reward==int(result['counts']['fail']==0)
    data={(c['family'],c['name']):c['detail'] for c in result['cases']}
    metrics={}
    for k in keys:
        if k in data:
            assert bounds[k]==data[k]['limit'], (name,k,bounds[k],data[k])
            metrics[k]=data[k]['value']
    failed=[(c['family'],c['name']) for c in result['cases'] if not c['pass']]
    return dict(name=name,reward=reward,correct=result['counts']['pass'],checks=result['counts']['total'],
                runtime=data['resource','elapsed'],rss=data['resource','sum_peak_mib'],
                violated=[f for f in labels[:-1] if any(ff==f for ff,k in failed)],
                failed=failed,values=metrics)

def margins(row):
    return {k:100*(1-row['values'][k]/v) for k,v in bounds.items()}

populations=['development','independent','replication1','replication2']
seeds=[817324106,4143095457,3578638337,766507932]
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','instantaneous','standalone_bypass','nop']
def binding(row):
    m=margins(row)
    return [m['pooled',ax] for ax in axes]+[min(m[f,ax] for f in labels[:-1]) for ax in axes]

def validate():
    oracles=[]
    for n,seed in zip(populations,seeds):
        path=(T/'tests' if n=='development' else ROOT/n)
        for script in ['test.sh','verify.py','generator.py','worker.py']:
            assert (T/'tests'/script).read_text().replace(str(seeds[0]),str(seed))==(path/script).read_text()
        one,two=(load(f'{n}-{j}') for j in (1,2))
        assert one['values']==two['values']
        for row in one,two:
            m=margins(row)
            assert row['reward']==1 and row['checks']==73 and row['runtime']*4<=1170
            print(row['name'],row['runtime'],row['rss'],min(m.values()),max(m.values()))
            print('outside 15-24:',[(k,v) for k,v in m.items() if not 15<=v<=24])
            assert len(m)==66 and min(m.values())>=15 and max(m.values())<=28
            assert min(binding(row))>=15 and max(binding(row))<=24
        oracles.append((one,two))
    avg={'values':{k:sum(one['values'][k] for one,two in oracles[1:])/3 for k in keys}}
    for row in (oracles[0][0],avg):
        m=margins(row)
        print('dev or three-seed mean',min(m.values()),max(m.values()))
    wrong=[load(n) for n in controls]
    for r in wrong:
        print(r['name'],r['reward'],r['correct'],r['checks'],r['runtime'],len(r['violated']))
        assert r['reward']==0
    for row in wrong[:4]:
        assert len(row['violated'])>=4
        assert all(k in keys for k in row['failed'])
        assert sum(sum(ff==f for ff,k in row['failed'])>=2 for f in labels[:-1])>=4
    assert wrong[4]['failed']==[('interface','no_readout')]
    assert wrong[5]['failed']==[('execution','stream')]
    with (ROOT/'metrics.csv').open('w') as out:
        w=csv.writer(out)
        w.writerow(['group','axis','ceiling',*[field for n in populations+['three_seed_mean'] for field in [n,n+'_margin_pct']],*controls[:-1]])
        for k in keys:
            fields=[field for r in [one for one,two in oracles]+[avg] for field in [r['values'][k],margins(r)[k]]]
            w.writerow([*k,bounds[k],*fields,*[r['values'][k] for r in wrong[:-1]]])
    return oracles,avg,wrong

if __name__=='__main__':
    validate()
