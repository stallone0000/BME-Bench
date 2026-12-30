"""Reconstruct and check the submitted files without running trajectory code."""
from pathlib import Path
import json,hashlib,sys
a = Path(__file__).resolve().parent
trial = Path(json.loads((a/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])
rollout, = trial.glob('agent/sessions/**/roll*.jsonl')
archive = a.parent.parent/'easy-pool'/(a.name+'__round-1')
saved = a/'a-controls/r1_winner'
src={}
count=0
for row in rollout.read_text().splitlines():
    event = json.loads(row)['payload']
    if event.get('type') != 'custom_tool_call':
        continue
    raw = event['input']
    if 'cat > eeg_recovery.py' in raw:
        script = raw.split('`')[1].replace('\\\\','\\')
        src['eeg_recovery.py']=script.split('\n',1)[1].split('\nPY\n')[0]+'\n'
        for part in script.split("path = Path('")[1:]:
            name=part.split("'")[0]
            head=(archive/'environment'/name).read_text().split('    # BEGIN SUBMISSION\n')[0]
            src[name]=head+part.split("'''")[1]
    if 'tools.apply_patch' in raw:
        patch=raw.split('`')[1].splitlines()
        assert patch[1].endswith('/eeg_recovery.py')
        lines=src['eeg_recovery.py'].splitlines(True)
        pos=0
        for hunk in ('\n'.join(patch[2:-1])).split('@@\n')[1:]:
            before=[s[1:]+'\n' for s in hunk.splitlines() if s.startswith((' ','-'))]
            after=[s[1:]+'\n' for s in hunk.splitlines() if s.startswith((' ','+'))]
            idx=next(k for k in range(pos,len(lines)) if lines[k:k+len(before)]==before)
            lines[idx:idx+len(before)]=after
            pos=idx+len(after)
        src['eeg_recovery.py']=''.join(lines)
        count+=1
assert count==2 and len(src)==3
for name,data in src.items():
    compile(data,name,'exec')
    if '--save' in sys.argv:
        (saved/name).write_text(data)
    assert (saved/name).read_text()==data
    print(hashlib.sha256(data.encode()).hexdigest(),name)
