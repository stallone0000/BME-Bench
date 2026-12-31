from pathlib import Path
import sys,shlex,json
log=Path(sys.argv[1])/'agent'
commands=[]
seen=[]
completed={}
session=next((log/'sessions').rglob('rollout*.jsonl')).read_text()
for line in (log/'codex.txt').read_text().splitlines():
    try: item=json.loads(line)
    except ValueError: continue
    if item["type"]=="item.completed": completed[item["item"]["id"]]=item["item"].get("exit_code")
    if item['type']!='item.started':continue
    obj=item['item']
    if obj['id'] not in ['item_'+str(i) for i in (11,13,26,37,41,45,51,57,66,70)]:continue
    seen.append(obj["id"])
    cmd=shlex.split(obj['command'])[2]
    assert json.dumps(cmd)[1:-1] in session
    print(obj['id'],len(cmd),json.dumps(cmd)[1:-1] in session, cmd[:80])
    for l in cmd.splitlines():
        if l.startswith(('python3 smoke.py','PYTHONPATH=',"sed -e 's/","cat >> /tmp/phantom_verify")):break
        commands.append(l)
assert len(seen)==10 and all(completed[x]==0 for x in seen)
Path('edits.sh').write_text('\n'.join(commands)+'\n')
import tempfile, subprocess, hashlib
control=Path('../a-controls/r1_winner').resolve()
with tempfile.TemporaryDirectory(dir='.') as tmp:
    env=Path('../../../easy-pool')/(control.parents[1].name+'__round-1')/'environment'
    for f in ('encoder.py','alignment.py'):
        (Path(tmp)/f).write_bytes((env/f).read_bytes())
    subprocess.run(['bash','-e'],cwd=tmp,input='\n'.join(l for l in commands if not l.startswith('cp phantom_fit.py /tmp/'))+'\n',text=True,check=True)
    for p in sorted(Path(tmp).glob('*.py')):
        assert p.read_bytes()==(control/p.name).read_bytes()
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name)
