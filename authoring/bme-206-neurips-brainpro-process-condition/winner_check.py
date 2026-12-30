"""Check the recovered submission against the last numbered file listing and patch."""
import hashlib,json,sys,subprocess
from pathlib import Path
trial=Path(sys.argv[1])
rollout=next(trial.glob('agent/sessions/*/*/*/*.jsonl'))
items=[json.loads(x)['payload'].get('item',{}) for x in rollout.read_text().splitlines()]
commands=[x for x in items if x.get('type')=='CommandExecution']
listing=next(x['aggregated_output'] for x in commands if x['command'][-1].startswith('nl -ba reconstruction.py')).splitlines()
assert len(listing)==138
change=next(x['changes'] for x in items if x.get('type')=='FileChange')
patch='--- reconstruction.py\n+++ reconstruction.py\n'+change['/workspace/reconstruction.py']['unified_diff']+'\n'
print('Original trial',trial.name)
print('Original reward',json.loads((trial/'verifier/results.json').read_text())['reward'])
for filename,lines in [('reconstruction.py',listing[:115]),('spatial.py',listing[115:])]:
    raw=Path('a-controls/r1_winner',filename).read_bytes()
    print(filename,hashlib.sha256(raw).hexdigest())
    text=raw.decode()
    if filename=='reconstruction.py':
        for part in change['/workspace/reconstruction.py']['unified_diff'].splitlines():
            if part.startswith(('+','-')):assert not part[1:].strip() or part[1:].strip().startswith(('#','"""'))
        text=subprocess.run(['patch','--quiet','-R','-F0','-o','-',str(Path('a-controls/r1_winner',filename))],input=patch,text=True,capture_output=True,check=True).stdout
    body=text.splitlines()
    for line in lines:
        num,content=line.split('\t',1)
        assert body[int(num)-1]==content,(line,body[int(num)-1])
    assert len(body)==int(num)
    print('Numbered lines checked through EOF',len(lines))
