from pathlib import Path
import hashlib,json
here=Path(__file__).resolve().parent
trial=next((here.parents[1]/'synth/harbor-jobs/bme-sol-bme-224-ieeejbhi-singlem-r1-a1-1798708515').glob('*__628p4KH'))
def scores(p):
    data=json.loads(p.read_text())
    assert data['counts']=={'total':66,'pass':66,'fail':0} and data['reward']==1.
    return data['metrics_summary']
x=scores(here/'results/r2/replay.json')
y=scores(trial/'verifier/results.json')
assert x==y and len(x)==7 and sum(map(len,x.values()))==42
print('R1 archived vs replay, 42/42 reported values identical')
for src in ['model.py','adapter.py']:
    p=here/'a-controls/r1_winner'/src
    print(hashlib.sha256(p.read_bytes()).hexdigest(), src)
