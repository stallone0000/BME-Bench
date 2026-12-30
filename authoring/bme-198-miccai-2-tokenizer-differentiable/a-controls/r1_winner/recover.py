"""Replay only the file edits from the audited completed command log."""
import json, shlex, shutil, subprocess
from pathlib import Path
here = Path(__file__).resolve().parent
root = here.parents[3]
job = next((root/'synth/harbor-jobs').glob('*198*1798623825/*__ZhK2reo/agent'))
src = root/'easy-pool'/(here.parents[1].name+'__round-1')/'environment/codec'
for name in ('svr.py','tta.py'):
    shutil.copy(src/name, here/'codec'/name)
commands = {}
for line in (job/'codex.txt').read_text().splitlines():
    if not line.startswith('{'): continue
    row = json.loads(line)
    item = row.get('item',{})
    if row['type']=='item.completed' and 'command' in item:
        commands[int(item['id'][5:])] = shlex.split(item['command'])[-1]
for n in (7,9,11,13,20,22,27,34,36,45,47,50,52,67,71):
    c=commands[n]
    if n in (13,22,36): c=c.splitlines()[0]
    elif n==27: c=c.splitlines()[1]
    else: c=c.split('\npython3 smoke.py')[0].split('\nOPENBLAS_')[0].split('\npython3 /tmp/')[0].split('\nsed -n')[0].split('\ncat Dockerfile')[0]
    print(n, c[:50], c[-35:])
    subprocess.run(['bash','-ec',c],cwd=here,check=True)
