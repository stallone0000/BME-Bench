"""Check winner provenance using the archived solver's own scores at full precision."""
from pathlib import Path
import hashlib,json
here=Path(__file__).resolve().parent
root=here.parents[2]
trial=root/'synth/harbor-jobs/bme-sol-bme-211-neurips-s-2-m-fo-r1-a1-1798702038/bme-211-neurips-s-2-m-former-spi__Rpck9cj'
archive=json.loads((trial/'verifier/results.json').read_text())
replay=json.loads((here/'replay.json').read_text())
for key in ['reward','metrics','counts','families']:
    assert archive[key]==replay[key],key
assert replay['reward']==1 and len(replay['metrics'])==7
print('Recovered winner reproduces all 42 hidden scores at full precision.')
winner=here.parent/'a-controls/r1_winner'
for f in [trial/'agent/codex.txt',trial/'verifier/results.json',here/'replay.py',winner/'circuit.py',winner/'receiver.py']:
    print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(root))
