"""Reconcile the private, reviewed edit-only script with the archived trial."""
from pathlib import Path
import json, shlex, subprocess, tempfile
here=Path(__file__).resolve().parent
attempt=json.loads((here.parent/'HARBOR-SOL62M-R0.json').read_text())['attempts'][0]
assert attempt['reward']==1
items={}
for line in (Path(attempt['trial_dir'])/'agent/codex.txt').read_text().splitlines():
    try:
        d=json.loads(line)
    except ValueError:
        continue
    if d['type']=='item.completed' and d['item']['type']=='command_execution':
        item=d['item']
        items[int(item['id'][5:])]=item
ids=[10,12,22,30,33,38,45,51,55,64,71,73,76,85,87,94]
script=''
for i in ids:
    command=shlex.split(items[i]['command'])[2]
    assert command==(here/f'{i}.txt').read_text()
    for line in command.splitlines():
        script+=line.replace('/tmp/wrist_', './wrist_')+'\n'
        if line=='PY' or line.startswith("sed -i"):
            break
    script+="\n"
assert script==(here/'replay.sh').read_text()
with tempfile.TemporaryDirectory(dir=here) as scratch:
    subprocess.run(['bash','-e',here/'replay.sh'],cwd=scratch,check=True)
    probe=items[82]['aggregated_output']
    snapshot=Path(scratch)/'wrist_comb_before_crest.py'
    assert len(snapshot.read_bytes())==13090
    assert '\n'.join(snapshot.read_text().splitlines()[:280]) in probe
    for f in ['utils_watch.py','activity_combination_loader.py']:
        assert (Path(scratch)/f).read_bytes()==(here.parent/'a-controls/r0_winner'/f).read_bytes()
print('16 edit commands, item 82 snapshot and both final modules matched')
