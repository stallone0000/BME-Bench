"""Verify solver reconstruction against the saved Harbor run."""
from pathlib import Path
import hashlib
import json

here = Path(__file__).resolve().parent
bench = here.parents[2]
task = here.parent.name
trial = bench / 'synth/harbor-jobs/bme-sol-bme-211-neurips-s-2-m-fo-r0-a1-1798695874/bme-211-neurips-s-2-m-former-spi__8sdsqff'
archive = json.loads((trial/'verifier/results.json').read_text())
replay = json.loads((here/'replay.json').read_text())
for key in ['reward', 'regimes', 'pooled', 'counts']:
    assert archive[key] == replay[key], key
print('Original and replay match at full precision across all 12 regimes and pooled losses.')
winner = here.parent / 'a-controls/r0_winner'
for f in [trial/'agent/trajectory.json', trial/'verifier/results.json', winner/'replay.sh',
          winner/'circuit.py', winner/'receiver.py']:
    print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(bench))
