from pathlib import Path
import sys, json
sys.path.insert(0,str(Path.cwd()))
from caps import caps,load,metrics,head,standard

labels = ['Miss','Artifact','Spike','Boundary','Source','BER']
def receipt(agent):
    trial, = Path('repair/harbor-final/sql-315-'+agent).glob('*__*')
    record = json.loads((trial/'result.json').read_text())
    results = json.loads((trial/'verifier/results.json').read_text())
    assert record['reward_valid'] and record['exception_info'] is None
    expected = float(agent=='oracle')
    assert results['reward'] == record['verifier_result']['rewards']['reward'] == expected
    assert float((trial/'verifier/reward.txt').read_text()) == expected
    assert results['counts']['total']==19
    return trial.name,record['task_checksum'],results

def scored(name):
    d = load('repair/'+name)
    assert d['reward']=='1.0' and d['passed']
    assert d['seconds'] < 120 and d['peak'] <= 3*1024**3
    return metrics(d)

def harbor_metrics(r):
    groups = list(r['regimes'].values())
    keys = list(r['pooled']['ceilings'])
    return [[r['pooled']['metrics'][key] for key in keys]]+[
        [max(row['metrics'][k] for row in groups if row['group']==g) for k in keys]
        for g in ['standard','stress']]+[[max(row['metrics']['ber'] for row in groups)]]

def table(datasets):
    print('| Gate | Axis | Ceiling | '+' | '.join(datasets)+' |')
    print('|---|---|---:|'+'---:|'*len(datasets))
    for i,limits in enumerate(caps):
        for j,c in enumerate(limits):
            if i==1 and j==0: continue
            gate = ['Pooled','Standard max','Stress max','All max'][i]
            if i==2 and j==0: gate='All max'
            axis = labels[j] if i<3 else labels[-1]
            values = [max(d[1][0],d[2][0]) if i==2 and j==0 else d[i][j] for d in datasets.values()]
            print(f'| {gate} | {axis} | {c:.3f} | '+' | '.join(f'{v:.6f} ({head(v,c):.2f}%)' for v in values)+' |')
def failed(name):
    r=load('repair/'+name)
    for i,values in enumerate(r['local']):
        lim=caps[1 if i in standard else 2]+caps[3]
        yield [n for n,x,y in zip(labels,values[:5]+[sum(values[5:])/2],lim) if x>y]
if __name__=='__main__':
    data = {n:scored(n) for n in sys.argv[1:]}
    table(data)
