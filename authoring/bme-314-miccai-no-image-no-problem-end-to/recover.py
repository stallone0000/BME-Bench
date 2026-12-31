"""Replay only the reviewed source edits from the archived trajectory."""
import json, subprocess
from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]
w=a/'a-controls/r0_winner'
tr=next(root.glob('synth/harbor-jobs/bme-sol-bme-314*r0-a1-1798717628/*/agent/trajectory.json'))
steps=json.loads(tr.read_text())['steps']
(w/'encoder.py').write_bytes((root/'easy-pool'/(a.name+'__round-0')/'environment/encoder.py').read_bytes())
for i in (9,17,28,32,36,43):
    src=steps[i]['tool_calls'][0]['arguments']['input'].split('`')[1].replace('\\\\','\\')
    if i==9:
        src=src.split('python3 smoke.py')[0]
    else:
        src=src[src.index("python3 - <<'PY'"):].split('\nPY\n')[0].split("p='/tmp/cinecheck.py'")[0]+'\nPY\n'
    subprocess.run(['bash','-ec',src],cwd=w,check=True)
