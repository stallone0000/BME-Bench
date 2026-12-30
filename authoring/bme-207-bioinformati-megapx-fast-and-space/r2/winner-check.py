from pathlib import Path
import json,hashlib
d=Path(__file__).resolve().parent
a=d.parent
trial=Path(json.loads((a/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads((p/'results.json').read_text())
x,y=load(trial/'verifier'),load(d/'archive')
for k in ['counts','metrics_mean','metrics_max','families']:
    assert x[k]==y[k], k
for p,q in zip(x['cases'],y['cases'],strict=True):
    for key in set(p)|set(q):
        if key!='runtime_sec':
            assert p[key]==q[key],key
assert x['counts']['fail']==0
assert (d/'archive/reward.txt').read_text().strip()=='1.0'
print(json.dumps(dict(source={f.name:sha(f) for f in (a/'a-controls/r1_winner').glob('*.cpp')},
    command_log=sha(trial/'agent/codex.txt'),edits=[f.name for f in sorted(d.glob('item_*'))],
    archive_reward=1.0,matching_epoch_frames=sum(len(c.get('digests',[])) for c in y['cases'])),indent=2))
