"""Replay only the inspected source edits, without the experimental branches."""
import json,hashlib,re
from pathlib import Path
root=Path(__file__).resolve().parents[4]
job=root/'synth/harbor-jobs/bme-sol-bme-170-cvpr-tell2adapt--r0-a1-1798603904'
trial=job/'bme-170-cvpr-tell2adapt-a-unifie__yY7yFKY'
traj=(trial/'agent/trajectory.json').read_bytes()
assert hashlib.sha256(traj).hexdigest()=='23104375f03cfba3e321ab81e0eab3a23273dbe479f274f2668bc7d10b82dbfd'
print('trajectory sha256',hashlib.sha256(traj).hexdigest())
steps={s['step_id']:s['tool_calls'][0]['arguments'].get('input') for s in json.loads(traj)['steps'] if s.get('tool_calls')}
base=root/'easy-pool'/(Path(__file__).resolve().parents[2].name+'__round-0')
orig=(base/'environment/component.py').read_bytes()
marker=b'    # === CINE EXTENSION ===\n'
p=Path('component.py')
p.write_bytes(orig.split(marker)[0]+marker+steps[11].split("<<'PY'\n")[1].split('\nPY\n')[0].replace('\\\\','\\').encode()+b'\n')
# 32 snapshots version c. 58's experiment is undone by step 65.
for k in [22,25,34,45,49,65,71,76]:
    body=steps[k].split("<<'PY'\n")[1].split('\nPY\n')[0].replace('\\\\','\\')
    body=body.replace("Path('/tmp/cine_version_c.py')","p")
    assert body.endswith('p.write_text(s)') and '__' not in body and '/tmp' not in body
    exec(body, {})
    print(k,hashlib.sha256(p.read_bytes()).hexdigest())
