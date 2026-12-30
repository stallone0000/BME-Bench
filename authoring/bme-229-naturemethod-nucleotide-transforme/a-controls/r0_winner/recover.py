from pathlib import Path
import json
root=Path.cwd().parents[3]
arch=root/'easy-pool'/(Path.cwd().parents[1].name+'__round-0')
traj=next(root.glob('synth/harbor-jobs/bme-sol-bme-229*nuc-r0*/*/agent/trajectory.json'))
steps={s['step_id']:s for s in json.loads(traj.read_text())['steps']}
def script(k):
    return steps[k]['tool_calls'][0]['arguments']['input'].split(chr(96))[1].replace(chr(92)*2,chr(92))
p=Path('layers.py')
p.write_bytes((arch/'environment/layers.py').read_bytes())
body=script(11).split("'EOF'\n")[1].split('\nEOF')[0]+'\n'
p.write_text(p.read_text().replace('        raise NotImplementedError\n',body))
for k in [16,22,30]:
    exec(script(k).split("'PY'\n")[1].split('\nPY\n')[0],{})
view=steps[34]['observation']['results'][0]['content']
s=p.read_text()
assert len(p.read_bytes())==14810
assert '\n'.join(s.splitlines()[55:285])+'\n'==json.loads(view.split('Output:\n\n')[1].splitlines()[0])['output'].split('total 52')[0]
for chunk in script(43).split('@@\n')[1:]:
    lines=chunk.split('*** End Patch')[0].splitlines(keepends=True)
    old=''.join(x[1:] for x in lines if x[0]!='+')
    new=''.join(x[1:] for x in lines if x[0]!='-')
    assert s.count(old)==1
    s=s.replace(old,new)
p.write_text(s)
