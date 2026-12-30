"""Verify the seven persisted model-writing commands in the original trial."""
import json,subprocess,tempfile,hashlib
from pathlib import Path
a=Path(__file__).resolve().parent
d=a/'a-controls/r1_winner'
trial=a.parents[1]/'synth/harbor-jobs/bme-sol-bme-195-naturemethod-tis-r1-a1-1798625747/bme-195-naturemethod-tissue-reco__KLNhQtU'
source,=(trial/'agent/sessions').rglob('*.jsonl')
cs=[i['command'][-1] for l in source.open() if (i:=json.loads(l)['payload'].get('item',{})).get('type')=='CommandExecution']
assert len(cs)==18
pieces=[]
for n in [3,4,8,9,10,13,17]:
    c=cs[n]
    if n==10:c=c.splitlines()[0]
    elif n!=3:c=c.split('\nPY\n')[0]+'\nPY'
    pieces.append(c+'\n')
    print('Command',n+1,'of 18',hashlib.sha256(c.encode()).hexdigest())
assert ''.join(pieces)==(d/'reproduce.sh').read_text()
with tempfile.TemporaryDirectory() as path:
    dest=Path(path)
    (dest/'models').mkdir()
    subprocess.run(['bash','-e',d/'reproduce.sh'],cwd=dest,check=True)
    for file in ['self_attention.py','model.py']:
        data=(dest/'models'/file).read_bytes()
        assert data==(d/'models'/file).read_bytes()
        print(file,len(data),hashlib.sha256(data).hexdigest())
print('Matched trajectory edits without smoke runs or scratch scripts.')
