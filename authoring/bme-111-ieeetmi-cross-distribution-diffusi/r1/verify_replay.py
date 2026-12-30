"""Compare the archived R0 trajectory and the reproduced control."""
import json
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
task = root.parent
trial = task.parents[1]/'synth/harbor-jobs/bme-sol-bme-111-ieeetmi-cross-di-r0-a1-1798576322/bme-111-ieeetmi-cross-distributi__e4qhgdy'
replay = json.loads((root/'replay.json').read_text())
original = json.loads((trial/'verifier/results.json').read_text())
for report in replay, original:
    del report['seconds']
    del next(case for case in report['cases'] if case['name']=='worker')['peak_bytes']
assert original == replay and replay['counts']=={'total':19,'pass':19,'fail':0}
print('R0 identical metrics and operator errors, 19 of 19, reward', (trial/'verifier/reward.txt').read_text().strip())
for fn,size in [('leapCT.py',14134),('detector.py',1752)]:
    content=(task/'a-controls/r0_winner'/fn).read_bytes()
    assert len(content)==size
    print(fn,len(content),hashlib.sha256(content).hexdigest())
