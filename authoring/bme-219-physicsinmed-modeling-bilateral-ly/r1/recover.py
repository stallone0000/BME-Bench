from pathlib import Path
import glob,json,subprocess,ast,shutil
here=Path(__file__).resolve().parent
dest=here.parent/'a-controls/r0_winner'
root=here.parents[2]
for name in ('unilateral.py','bilateral.py'):
 shutil.copy(root/f'easy-pool/{here.parent.name}__round-0/environment'/name,dest)
calls=[json.loads(l)['payload'] for l in next(root.glob('synth/harbor-jobs/bme-sol-bme-219-physicsinmed-mod-r0-a1-1798698889/**/rollout*jsonl')).read_text().splitlines()]
for c in calls:
 if c.get('type')!='custom_tool_call':continue
 s=c['input']
 if "p = Path('unilateral.py')" in s:
  code=s.split("<<'PY'\n")[1].split('\nPY')[0].replace('\\\\','\\')
  assert all(type(n) in [ast.ImportFrom,ast.Assign,ast.Expr] for n in ast.parse(code).body)
  subprocess.run(['python3','-c',code],cwd=dest,check=True)
 if 'cmd:`cat > planner.py' in s:
  (dest/'planner.py').write_text(s.split("<<'PY'\n")[1].split('\nPY')[0]+'\n')
 if 'tools.apply_patch(' in s:
  path=dest/'planner.py'
  lines=path.read_text().splitlines()
  for h in s.split('*** End Patch')[0].split('\n@@\n')[1:]:
   old=[l[1:] for l in h.splitlines() if not l.startswith('+')]
   new=[l[1:] for l in h.splitlines() if not l.startswith('-')]
   i,=[i for i in range(len(lines)) if lines[i:i+len(old)]==old]
   lines[i:i+len(old)]=new
  path.write_text('\n'.join(lines)+'\n')
