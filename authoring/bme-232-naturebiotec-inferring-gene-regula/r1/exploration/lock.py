import json
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[2]/'tasks'/root.parent.name
def scores(label):
    data=json.loads((root/label/'results.json').read_text())
    assert data['reward']==1 and data['counts']['total']==49
    return [r['metrics']['loss'] for r in data['cases'] if 'loss' in r.get('metrics',{})]
caps=[]
for i,(x,y) in enumerate(zip(scores('devcal'),scores('altcal'))):
    cap=round((x+y)/2/(.815 if i>=20 else .80),3)
    print(i,cap,'%.2f %.2f'%(100*(1-x/cap),100*(1-y/cap)))
    caps.append(cap)
limits=[caps[i:i+5] for i in range(0,25,5)]
verifier=task/'tests/verify_worker.py'
contract=task/'environment/CONTRACT.md'
code=verifier.read_text()
assert 'CAPS = np.ones((5,5))' in code
verifier.write_text(code.replace('CAPS = np.ones((5,5))','CAPS = np.array([\n'+''.join('    '+str(row)+',\n' for row in limits)+'])'))
with contract.open('a') as file:
    for name,row in zip(['Regime 1','Regime 2','Regime 3','Regime 4','Pooled'],limits):
        print('| '+name+' | '+' | '.join(f'{x:.3f}' for x in row)+' |',file=file)
