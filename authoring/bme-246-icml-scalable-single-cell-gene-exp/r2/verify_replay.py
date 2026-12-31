from pathlib import Path
from extract import a,w
import hashlib,json
original=json.loads((w/'verifier/results.json').read_text())
replay=json.loads((a/'r2/replay.json').read_text())
assert replay['counts']==original['counts']==dict(total=83,**{'pass':83},fail=0)
assert original['reward']==replay['reward']==1
assert original['regime_metrics']==replay['regime_metrics']
print('All 42 metric records match the winning job. 83/83 checks passed.')
for name in ['reconstruction.py','nnets.py']:
    data=(a/'a-controls/r1_winner'/name).read_bytes()
    assert data==(a/'r2'/name).read_bytes()
    print(hashlib.sha256(data).hexdigest(),name)
