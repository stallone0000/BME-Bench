"""Compare all archived accuracy measurements, leaving wall time and memory free."""
import hashlib,json
from pathlib import Path
a=Path(__file__).resolve().parents[2]
r=a.parents[1]
trial=r/'synth/harbor-jobs/bme-sol-bme-248-neurips-muss-a-m-r0-a1-1798643557/bme-248-neurips-muss-a-multi-sca__9rSoaat'
old=json.loads((trial/'verifier/results.json').read_text())
new=json.loads((a/'r1-evidence/replay.json').read_text())
assert new['reward']==old['reward']==1.0
for key in ['pooled','max_regime','regimes']:
    assert new['summary'][key]==old['summary'][key],key
assert old['counts']==new['counts']
print('Replayed Round 0 reward, check counts, all 60 regime values, ten pooled and maximum losses agree exactly.')
for p in (trial/'agent/trajectory.json',trial/'verifier/results.json',a/'a-controls/r0_winner/encoder.py',a/'a-controls/r0_winner/spatial_reconstruction.py'):
    print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(r))
