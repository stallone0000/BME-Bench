"""Compare archived and replayed outputs and bind them to the recovered sources."""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
trial=Path(json.loads((root.parent/'HARBOR-SOL62M-R0.json').read_text())['attempts'][0]['trial_dir'])
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
origin=read(trial/'verifier/results.json')
run=read(root/'archive/results.json')
assert run['counts']==origin['counts']==dict(total=28,**{'pass':28},fail=0)
for k in ('metrics_mean','metrics_max','families'):
    assert run[k]==origin[k],k
for a,b in zip(origin['cases'],run['cases'],strict=True):
    for k in ('family','name','passed','E','W','panels','lanes','metrics'):
        assert a.get(k)==b.get(k),(a,b)
winner=root.parent/'a-controls/r0_winner'
sizes={p.name:p.stat().st_size for p in winner.glob('*.cpp')}
assert sizes=={'mutate.cpp':2288,'hibf_util.cpp':49832}
proof=dict(trajectory_sha256=sha(trial/'agent/trajectory.json'),
           steps=[15,16,29,42,52,57,65,71,81,92],source_sizes=sizes,
           sha256={p.name:sha(p) for p in winner.glob('*.cpp')},
           matched_archived_scored_batches=12,archived_replay_reward=1.0)
print(json.dumps(proof,indent=2))
