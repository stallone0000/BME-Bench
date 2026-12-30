"""Check the replay inputs against the archived tree and original session."""
from pathlib import Path
import json,hashlib
a = Path(__file__).resolve().parent
trial = Path(json.loads((a/'HARBOR-SOL62M-R0.json').read_text())['attempts'][0]['trial_dir'])
rollout, = trial.glob('agent/sessions/**/roll*.jsonl')
archive = a.parent.parent/'easy-pool'/(a.name+'__round-0')
saved = a/'a-controls/r0_winner'
seen = set()
for row in rollout.read_text().splitlines():
    event = json.loads(row)['payload']
    if event.get('type') != 'custom_tool_call' or 'tools.apply_patch' not in event['input']:
        continue
    raw = event['input'].split('`')[1]
    assert '\\' not in raw and '$' not in raw
    patch = raw.splitlines()
    name = patch[1].split('/')[-1]
    assert (saved/(name+'.patch')).read_text()==raw
    src = (archive/'environment'/name).read_text()
    before = ''.join(line[1:]+'\n' for line in patch[3:-1] if line.startswith((' ','-')))
    after = ''.join(line[1:]+'\n' for line in patch[3:-1] if line.startswith((' ','+')))
    assert src.count(before)==1
    data=src.replace(before,after).encode()
    assert (saved/name).read_bytes()==data
    print(hashlib.sha256(data).hexdigest(),name)
    seen.add(name)
assert seen=={'model.py','gaussian_diffusion.py'}
