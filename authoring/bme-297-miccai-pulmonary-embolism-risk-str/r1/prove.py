"""Verify the preserved solution using the full archived trial, including all metrics."""
import hashlib, json
from pathlib import Path
here = Path(__file__).resolve().parent
archive = here / 'logs/r0_winner_archive'
trial = here.parents[2] / 'synth/harbor-jobs/bme-sol-bme-297-miccai-pulmonary-r0-a1-1798714294/bme-297-miccai-pulmonary-embolis__vpnJyBY'
def values(folder, reward):
    d=json.loads((folder/'results.json').read_text())
    assert d['reward']==reward==float((folder/'reward.txt').read_text())
    assert all(v['passed'] for k,v in d['families'].items() if not k.startswith(('regime_','pooled')))
    return {c['name']:c['value'] for c in d['cases'] if 'value' in c}
old=values(trial/'verifier',1.)
assert old==values(archive,1.) and len(old)==78
print('Archive matches original trial on all 78 unrounded metrics.')
new=here/'logs/winner6'
assert len(values(new,0.))==30
for src in sorted((here.parent/'a-controls/r0_winner').glob('*.py')):
    signature = hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name
    assert all(signature in (folder/'run.log').read_text() for folder in (archive,new))
    print(signature)
print("Identical files in both runs. Round 1 integration passed. Scoring rejected.")
