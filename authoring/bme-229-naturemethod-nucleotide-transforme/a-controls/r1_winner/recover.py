"""Run here to reconstruct from the recorded editor commands."""
import json
from pathlib import Path
root=Path.cwd().parents[3]
arch=root/'easy-pool'/(Path.cwd().parents[1].name+'__round-1')
traj=next(root.glob('synth/harbor-jobs/bme-sol-bme-229*nuc-r1-a1-1798634158/*/agent/trajectory.json'))
steps={s['step_id']:s for s in json.loads(traj.read_text())['steps']}
def script(k):
    return steps[k]['tool_calls'][0]['arguments']['input'].split(chr(96))[1].replace(chr(92)*2,chr(92)).split("'PY'\n")[1].split('\nPY\n')[0]
p=Path('layers.py')
p.write_text((arch/'environment/layers.py').read_text().replace('        raise NotImplementedError\n',script(10)+'\n'))
for k in (20,32,39,43,48):
    exec(script(k).replace('/workspace/layers.py','layers.py'),{})
compile(p.read_text(),str(p),'exec')
