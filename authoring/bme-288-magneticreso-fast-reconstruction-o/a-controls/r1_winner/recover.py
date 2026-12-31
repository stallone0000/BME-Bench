import shlex,json
from pathlib import Path
root=Path(__file__).resolve().parents[4]
trace=next(root.glob('synth/harbor-jobs/bme-sol-bme-288*fas-r1-a1-1798720302/*__e48gVDx/agent/codex.txt'))
out=[]
for line in trace.read_text().splitlines():
 d=json.loads(line)
 i=d.get('item',{})
 if d['type']!='item.completed' or 'command' not in i:continue
 k=int(i['id'][5:])
 if k in [10,26,30,32,41,58,60,63,70,79,81,85,90,93]:
  assert i['exit_code']==0
  cmd=shlex.split(i['command'])[2]
  if cmd.startswith('cp '):cmd=cmd.split('\n',1)[1]
  out.append('# '+i['id']+'\n'+cmd.rsplit('\nPY\n',1)[0]+'\nPY\n')
  if k==30:out.append(next(l for l in cmd.splitlines() if l.startswith('sed -i'))+'\n')
assert len(out)==15
Path('replay.sh').write_text(''.join(out))
