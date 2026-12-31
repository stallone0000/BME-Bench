import json,shlex,tempfile,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
d=Path(json.loads((root.parent/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])
cmds={}
for line in (d/'agent/codex.txt').read_text().splitlines():
    try:j=json.loads(line)
    except ValueError:continue
    if j['type']=='item.completed' and j['item']['type']=='command_execution':
        c=j['item']
        cmds[int(c['id'][5:])]=shlex.split(c['command'])[2]
script='set -eu\n'
for i in [9,12,19,22,28,31,34,38,41,44,50,56,63,65,72,79,83,88,93]:
    for line in cmds[i].splitlines():
        script+=line.replace('/tmp/wrist_', '../../r2/replay/wrist_')+'\n'
        if line=='PY' or line.startswith('sed -i'):break
stored=(root/'replay.sh').read_text()
assert script.split()==stored.split()
with tempfile.TemporaryDirectory(dir=root) as wd:
    subprocess.run(['bash','-e'],input=stored.replace('../../r2/replay/wrist_', './wrist_'),text=True,check=True,cwd=wd)
    for p in (root.parent/'a-controls/r1_winner').glob('*.py'):
        assert p.read_bytes()==(Path(wd)/p.name).read_bytes()
        print(p.name,'matches original replay byte for byte')
def scores(path):
    doc=json.loads(path.read_text())
    assert doc['reward']==1.0 and doc['counts']['pass']==57
    return {c['name']:(c['value'],c['windows']) for c in doc['cases'] if 'windows' in c}
old=scores(d/'verifier/results.json')
assert len(old)==25 and old==scores(root/'parity/results.json')
print('All 25 window counts and unrounded metrics identical to winning trial')
