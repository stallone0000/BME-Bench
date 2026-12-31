from pathlib import Path
import json,re,subprocess,shutil
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
dst=a/'a-controls/r1_winner'
shutil.copy(root/'easy-pool'/(a.name+'__round-1')/'environment/registration.py',dst)
src=next(root.glob('synth/harbor-jobs/bme-sol-bme-216-naturecommun-ada-r1-a1-1798703208/*/agent/trajectory.json'))
def edit(i):
    return json.loads(src.read_text())['steps'][i]['tool_calls'][0]['arguments']['input']
for i in (11,12):
    cmd=edit(i).split(chr(96))[1].replace('/workspace/','').split('python3 smoke.py')[0]
    subprocess.run(['bash','-ec',cmd],cwd=dst,check=True)
for i in (34,51):
    for patch in edit(i).split('*** Update File: /workspace/')[1:]:
        name,body=patch.split('\n',1)
        f=dst/name
        s=f.read_text()
        for chunk in body.split('*** End Patch')[0].split('@@\n')[1:]:
            old=''.join(l[1:] for l in chunk.splitlines(True) if l.startswith((' ','-')))
            new=''.join(l[1:] for l in chunk.splitlines(True) if l.startswith((' ','+')))
            assert old and s.count(old)==1,(name,old)
            s=s.replace(old,new)
        f.write_text(s)
