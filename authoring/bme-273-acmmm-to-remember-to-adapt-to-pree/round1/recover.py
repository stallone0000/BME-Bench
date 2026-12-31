from pathlib import Path
import json, os, ast, shutil
r=Path(__file__).resolve().parents[1]
orig=r.parents[1]/'easy-pool'/(r.name+'__round-0')
out=r/'a-controls/r0_winner'
out.mkdir(exist_ok=True)
if not (out/'solve.sh').exists():
    shutil.copy2(orig/'solution/solve.sh',out)
assert (out/'solve.sh').read_bytes()==(orig/'solution/solve.sh').read_bytes()
import hashlib
digest, filename=(r/'round1/trajectory.sha256').read_text().strip().split(maxsplit=1)
trajectory=Path(filename)
assert hashlib.sha256(trajectory.read_bytes()).hexdigest()==digest
traj=json.loads(trajectory.read_text())
edits={s['step_id']:s['tool_calls'][0]['arguments']['input'].split('cmd:`')[1].split('`,yield_time_ms')[0].replace('\\\\','\\') for s in traj['steps'] if s['step_id'] in [11,16,19,28,32,39,41,52,57,62,66,75]}
files={}
for k,n in [('trainer.py','trainer'),('utils/util.py','util')]:
    a,b=(orig/'environment'/k).read_text().split('# BEGIN EDIT\n')
    files[k]=a+'# BEGIN EDIT\n'+edits[11].split('pulse_'+n+"_edit <<'EOF'\n")[1].split('EOF\n')[0]+'# END EDIT'+b.split('# END EDIT')[1]
class Buffer:
    def __init__(self,name):
        assert name in files
        self.name=name
    def read_text(self): return files[self.name]
    def write_text(self,s): files[self.name]=s
# Steps 35 and 39 temporarily change composite weights and restore step 32.
for i,cmd in edits.items():
    if i==11: continue
    if i==19:
        files['trainer.py']=files['trainer.py'].replace('updated = past_axes + innovation','updated = past_axes + 0.15 * innovation')
        continue
    src=cmd.split("python3 - <<'PY'\nfrom pathlib import Path\n")[1].split('\nPY\n')[0]
    for node in ast.walk(ast.parse(src)):
        if isinstance(node,ast.Attribute): assert node.attr in ['index','replace','read_text','write_text']
    exec(src,{'Path':Buffer,'__builtins__':{}})
for k,n in [('trainer.py','update.py'),('utils/util.py','features.py')]:
    body=files[k].split('# BEGIN EDIT\n')[1].split('# END EDIT')[0]
    if (out/n).exists():
        assert (out/n).read_text()==body
    else:
        (out/n).write_text(body)
    print(k,len(files[k].splitlines()))
obs=next(s for s in traj['steps'] if s['step_id']==79)['observation']['results'][0]['content']
output=json.loads(obs.split('Output:\n\n')[1])['output']
assert ''.join(files['trainer.py'].splitlines(True)[299:400]) in output
assert ''.join(files['utils/util.py'].splitlines(True)[:18]) in output
