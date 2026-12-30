import json,glob,subprocess,tempfile,shutil,hashlib
from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]
d=a/'a-controls/r1_winner'
traj=next(root.glob('synth/harbor-jobs/*gpup-r1-a1-1798601409/*__*/agent/trajectory.json'))
print('trajectory',hashlib.sha256(traj.read_bytes()).hexdigest())
with tempfile.TemporaryDirectory() as tmp:
 w=Path(tmp)
 for f in ['tuningconfigs.hpp','pairhmm_kernels.cuh']:
  shutil.copy(root/'easy-pool'/(a.name+'__round-1')/'environment'/f,w)
 for step in json.loads(traj.read_text())['steps']:
  if step['step_id'] in [10,14,28,36,47,59,66,71]:
   cmd=step['tool_calls'][0]['arguments']['input'].split('cmd:`')[1].split('`')[0].replace('\\\\','\\')
   cmd=cmd[:cmd.index('p.write_text(s)')+len('p.write_text(s)')] if step['step_id']==66 else cmd.rsplit('\nPY',1)[0]
   subprocess.run(['bash','-eu'],input=cmd.replace('/tmp/stream_planner.txt','stream_planner.txt')+'\nPY\n',text=True,cwd=w,check=True)
 for f in ['tuningconfigs.hpp','pairhmm_kernels.cuh']:
  print(f,hashlib.sha256((w/f).read_bytes()).hexdigest())
  shutil.copy(w/f,d/f)
