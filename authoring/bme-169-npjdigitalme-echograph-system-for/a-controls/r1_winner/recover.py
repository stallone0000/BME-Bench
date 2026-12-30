"""Reapply only the workspace changes logged by the solver."""
from pathlib import Path
import sys, json, subprocess, shutil
a=Path(__file__).resolve().parents[2]
src=a.parents[1]/'easy-pool'/(a.name+'__round-1')/'environment'
trial=Path(json.loads((a/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])
for f in ['relation.py','rewards.py']:
    shutil.copy(src/f,f)
lines=next((trial/'agent/sessions').rglob('*.jsonl')).read_text().splitlines()
for idx in [50,57,70,77,115,175,200,230,245,293]:
    cmd=json.loads(lines[idx])['payload']['input'].split(chr(96))[1]
    assert '\\' not in cmd
    if idx==70:
        assert cmd.startswith('cat >> relation.py') and cmd.endswith('\nPY')
        with open('relation.py','a') as f:
            f.write(cmd.split('\n',1)[1][:-2])
    else:
        subprocess.run(['apply_patch'], input=cmd+'\n',text=True,check=True)
