import json,hashlib
from pathlib import Path
runs=Path('../../../synth/harbor-jobs')
path=next(runs.glob('bme-sol-bme-229*nuc-r1-a1-1798634158/*/verifier/results.json'))
d=json.loads(Path('old/results.json').read_text())
orig=json.loads(path.read_text())
assert d['reward']==orig['reward']==1
for k in ['pooled','worst','regimes','conservation_max']:
 assert d['summary'][k]==orig['summary'][k],k
 print('Exact match',k)
print('Winner SHA-256',hashlib.sha256(Path('../a-controls/r1_winner/layers.py').read_bytes()).hexdigest())
