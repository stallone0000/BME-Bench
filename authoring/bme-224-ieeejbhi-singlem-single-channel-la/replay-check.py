import json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
trial=next((here.parents[1]/'synth/harbor-jobs/bme-sol-bme-224-ieeejbhi-singlem-r0-a1-1798701925').glob('*__LziNZmR'))
def scores(p):
    data=json.loads(p.read_text())
    assert data['counts']=={'total':33,'pass':33,'fail':0}
    return {c['name']:c['details']['metrics'] for c in data['cases'] if 'metrics' in c['details']}
a=scores(here/'results/r1/replay.json')
b=scores(trial/'verifier/results.json')
assert a==b and len(a)==13
print('R0 archived vs replay, 52/52 reported values identical')
for src in ['model.py','adapter.py']:
    p=here/'a-controls/r0_winner'/src
    print(hashlib.sha256(p.read_bytes()).hexdigest(), src)
