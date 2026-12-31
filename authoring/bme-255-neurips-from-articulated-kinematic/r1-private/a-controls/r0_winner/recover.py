"""Recreate the winning module from the inspected workspace edits only.
Arguments are the original trajectory.json and the archived starter file.
"""
import hashlib, json, pathlib, subprocess, sys
from tempfile import TemporaryDirectory
P = pathlib.Path
trajectory = P(sys.argv[1]).read_bytes()
steps = {s['step_id']: s for s in json.loads(trajectory)['steps']}
edits = [9,14,18,22,31,39,48,52,58]
with TemporaryDirectory() as tmp:
    path = P(tmp)/'action_utils.py'
    path.write_bytes(P(sys.argv[2]).read_bytes())
    for i in edits:
        js = steps[i]['tool_calls'][0]['arguments']['input']
        cmd = js.split(chr(96))[1].replace(chr(92)*2,chr(92))
        if cmd.startswith('cp '):
            cmd = cmd.split('\n',1)[1]
        cmd = cmd.split('\nPYTHONPATH=')[0].split('\npython3 smoke.py')[0]
        subprocess.run(['bash','-ec',cmd],cwd=tmp,check=True)
    data = path.read_bytes()
    P('action_utils.py').write_bytes(data)
    P('receipt.json').write_text(json.dumps(dict(steps=edits,trajectory_sha256=hashlib.sha256(trajectory).hexdigest(),module_sha256=hashlib.sha256(data).hexdigest()),indent=2)+'\n')
