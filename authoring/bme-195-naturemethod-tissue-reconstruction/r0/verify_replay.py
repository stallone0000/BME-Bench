"""Check the precise edit stream against the separately logged shell commands."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
a=Path(__file__).resolve().parents[1]
log=next(a.parents[1].glob('synth/harbor-jobs/*195*/*LReK3KH/agent/codex.txt'))
pieces=[]
for line in log.read_text().splitlines():
    if not line.startswith('{"type":"item.completed"'):
        continue
    item=json.loads(line)['item']
    if item['type']!='command_execution':
        continue
    cmd=shlex.split(item['command'])[2]
    if 'cat > models/' in cmd or ("Path('models/" in cmd and 'write_text' in cmd):
        assert item['exit_code']==0
        print(item['id'])
        part=cmd.split('\ncd /workspace')[0]
        pieces.append('\n'.join(l for l in part.splitlines() if not l.startswith('cp models/')))
reference='set -eu\nmkdir models\n'+'\n'.join(pieces)+'\n'
script=a/'r0/replay.sh'
assert len(pieces)==10 and script.read_text()==reference
with tempfile.TemporaryDirectory() as d:
    subprocess.run(['bash',str(script)],cwd=d,check=True,stdout=subprocess.DEVNULL)
    for name in ('model.py','self_attention.py'):
        p=Path(d)/'models'/name
        assert p.read_bytes()==(a/'a-controls/r0_winner'/name).read_bytes()
        print(name,len(p.read_bytes()),hashlib.sha256(p.read_bytes()).hexdigest())
