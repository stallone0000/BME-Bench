from pathlib import Path
import json,hashlib
a=Path(__file__).resolve().parent
base=a.parents[1]
trial=next((base/'synth/harbor-jobs/bme-sol-bme-144-bioinformati-sou-r1-a1-1798607947').glob('*__hEmyg2C'))
def scores(p):
    r=json.loads(p.read_text())
    assert r['reward']==1.0
    for item in r['metrics']['experiments'].values():
        del item['disc_sec'],item['lane_sec']
    return r['metrics']
m=scores(trial/'verifier/results.json')
replay=scores(a/'r2-results/original/results.json')
print('trial',trial.name)
for f in [trial/'agent/trajectory.json',a/'r1-archive/replay.sh',*(a/'a-controls/r1_winner').glob('*.py')]:
    print(hashlib.sha256(f.read_bytes()).hexdigest(),f.name)
print('Original',m['pooled'])
print('Replay',replay['pooled'])
assert replay==m
print('PASS all experiment, lane, regime and pooled scores exactly equal')
