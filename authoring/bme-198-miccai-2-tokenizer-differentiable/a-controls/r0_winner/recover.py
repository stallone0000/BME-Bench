"""Extract the eight file-writing commands and ten subsequent patches only."""
import json, re, shlex, shutil, subprocess
from pathlib import Path
here = Path(__file__).resolve().parent
root = here.parents[3]
job = next((root/'synth/harbor-jobs').glob('*198*9073/*__*/agent'))
src = root/'easy-pool'/(here.parents[1].name+'__round-0')/'environment/codec'
for name in ('svr.py','tta.py'):
    shutil.copy(src/name, here/'codec'/name)
for line in (job/'codex.txt').read_text().splitlines():
    if not line.startswith('{'): continue
    row = json.loads(line)
    item = row.get('item',{})
    if row['type']!='item.completed' or item.get('id') not in [f'item_{n}' for n in (11,13,41,43,53,62,74,83)]: continue
    print(item['id'],item['exit_code'],item['aggregated_output'][:100])
    cmd=shlex.split(item['command'])[-1]
    if item['id']=='item_13':
        (here/'codec/_quadrature.py').write_text(cmd.split('\n',1)[1].split('\nPY\n')[0]+'\n')
    body=cmd.split("python3 - <<'PY'\n")[1].split('\nPY')[0]
    subprocess.run(['python3','-c',body],cwd=here,check=True)
    if item['id']=='item_83':
        path=here/'codec/svr.py'
        path.write_text(path.read_text().replace('threadpool_limits(limits=2','threadpool_limits(limits=1'))
count=0
for line in next(job.glob('sessions/*/*/*/*jsonl')).read_text().splitlines():
    d=json.loads(line)['payload']
    if d.get('type')!='custom_tool_call':continue
    for p in re.findall(r'\*\*\* Begin Patch.*?\*\*\* End Patch',d['input'],re.S):
        subprocess.run(['apply_patch'],input=p.replace('/workspace/codec/','codec/')+'\n',text=True,cwd=here,check=True)
        count+=1
assert count==10
