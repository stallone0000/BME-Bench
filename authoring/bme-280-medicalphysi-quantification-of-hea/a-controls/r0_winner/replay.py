"""Rebuild the winning suffix from the six completed edits in the trial log."""
import json, shlex, subprocess, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[4]
name=Path(__file__).resolve().parents[2].name
log=next(root.glob('synth/harbor-jobs/bme-sol-bme-280-medicalphysi-qua-r0-a1-1798708704/*/agent/codex.txt'))
starter=(root/'easy-pool'/(name+'__round-0')/'environment/helpers.py').read_bytes()
assert len(starter)==3951
p=Path('helpers.py')
p.write_bytes(starter)
edits=[]
for line in log.read_text().splitlines():
    d=json.loads(line).get('item',{})
    if 'command' not in d or 'exit_code' not in d or d['exit_code'] is None: continue
    cmd=shlex.split(d['command'])[2]
    if cmd.startswith("sed -n "):
        listing = d["aggregated_output"]
    if len(edits)==5 and "write_bytes" in cmd:
        assert "".join(p.read_text().splitlines(keepends=True)[97:500]) == listing
        print("Verified trial source listing after edit 5",file=__import__("sys").stderr)
    if cmd.startswith('cat >> helpers.py'):
        p.write_bytes(starter+(cmd.split('\n',1)[1].split('\nPY\n')[0]+'\n').encode())
    elif 'write_bytes' in cmd:
        code=cmd.split("python3 - <<'PY'\n")[1].split('\nPY\n')[0]
        subprocess.run(['python3','-c',code],check=True)
    else: continue
    edits.append(hashlib.sha256(p.read_bytes()).hexdigest())
assert len(edits)==6 and p.read_bytes().startswith(starter)
Path('suffix.py').write_bytes(p.read_bytes()[3951:])
print(*edits,sep='\n')
