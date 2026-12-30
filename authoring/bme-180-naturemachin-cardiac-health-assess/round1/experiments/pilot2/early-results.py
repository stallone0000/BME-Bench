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
if __name__=='__main__':
    candidates=['development-1','development-2','independent-1','independent-2','r0_winner',
                'strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
    allrows=[load(n) for n in candidates]
    for i,row in enumerate(allrows):
        assert row['reward']==int(i<4)
        print(row['name'],row['correct'],row['checks'],row['runtime'],row['rss'],len(row['violated']))
        if i<4:
            m=margins(row)
            print(min(m.values()),max(m.values()))
            assert len(m)==66 and min(m.values())>=15 and max(m.values())<=24
            assert row['runtime']*4<=1170 and row['checks']==73
    for i in (0,2):
        assert allrows[i]['values']==allrows[i+1]['values']
    for i in (4,5):
        assert len(allrows[i]['violated'])>=4
        assert all(k in keys for k in allrows[i]['failed'])
        assert sum(sum(ff==f for ff,k in allrows[i]['failed'])>=2 for f in labels[:-1])>=4
    assert allrows[7]['failed']==[('interface','no_readout')]
    with (ROOT/'metrics.csv').open('w') as out:
        w=csv.writer(out)
        w.writerow(['group','axis','ceiling','dev','dev_margin_pct','validation','validation_margin_pct',*candidates[4:-1]])
        for k in keys:
            w.writerow([*k,bounds[k],allrows[0]['values'][k],margins(allrows[0])[k],allrows[2]['values'][k],margins(allrows[2])[k],*[r['values'][k] for r in allrows[4:-1]]])
    print('All acceptance checks passed')
