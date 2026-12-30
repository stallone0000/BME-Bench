from pathlib import Path
import json,hashlib
root=Path('../..')
job=next(root.glob('synth/harbor-jobs/bme-sol-bme-173-*-r1-a1-1798611032/*/agent/trajectory.json'))
src=root/'easy-pool'/(Path.cwd().name+'__round-1')/'environment'/'engine.py'
folder=Path('a-controls/r1_winner')
files={'engine.py':src.read_text(),'telemetry.py':''}
for step in json.loads(job.read_text())['steps']:
    if step['step_id']==12:
        payload=step['tool_calls'][0]['arguments']['input']
        files['telemetry.py']=payload.split("<<'PY'\n")[1].split('\nPY')[0]+'\n'
        (folder/'12.src').write_text(files['telemetry.py'])
    if step['step_id'] not in (11,22,23):continue
    patch=step['tool_calls'][0]['arguments']['input'].split('apply_patch(`')[1].split('`))')[0]
    (folder/(str(step['step_id'])+'.patch')).write_text(patch+'\n')
    name=patch.splitlines()[1].split('/')[-1]
    diffs='\n'.join(patch.splitlines()[2:-1]).split('@@\n')
    for hunk in filter(None,diffs):
        lines=hunk.splitlines()
        old=''.join(line[1:]+'\n' for line in lines if line[0]!='+')
        new=''.join(line[1:]+'\n' for line in lines if line[0]!='-')
        assert files[name].count(old)==1
        files[name]=files[name].replace(old,new)
for name,data in files.items():
    (folder/name).write_text(data)
for f in [job,src,*[folder/k for k in files]]:print(hashlib.sha256(f.read_bytes()).hexdigest(),f)
