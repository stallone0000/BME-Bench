import json,pathlib
p=pathlib.Path.cwd()
d=json.load(open(p/'HARBOR-SOL62M-R1.json'))['attempts'][0]
steps=json.load(open(d['trial_dir']+'/agent/trajectory.json'))['steps']
import subprocess,shutil
dst=p/'a-controls/r1_winner'
for name in ('vertex_labeling_util.py','v_optimizer.py'):
    shutil.copyfile(p.parents[1]/'easy-pool'/(p.name+'__round-1')/'environment'/name,dst/name)
for i in (9,10,11,24,43,48,52,61,68,76):
    cmd=steps[i]['tool_calls'][0]['arguments']['input'].split(chr(96))[1].replace(chr(92)*2,chr(92))
    cmd=cmd.split('\nPY\n')[0].removesuffix('\nPY')+'\nPY'
    cmd='\n'.join(l for l in cmd.splitlines() if not l.startswith(('cp lineage_archive','g++ ')))
    subprocess.run(['bash','-ec',cmd],cwd=dst,check=True)
