"""Recreate final surviving writes. Steps 43 and 63 were reverted at 47 and 65."""
import hashlib,json,subprocess,tempfile,shutil
from pathlib import Path
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
trial,=(root/'synth/harbor-jobs').glob('*287*1798715261/*__VXheFAb')
steps={s['step_id']:s for s in json.loads((trial/'agent/trajectory.json').read_text())['steps']}
assert (trial/'verifier/reward.txt').read_text().strip()=='1.0'
def command(i):
    return steps[i]['tool_calls'][0]['arguments']['input'].split(chr(96))[1].replace('\\\\','\\')
for i,j,label in [(43,47,'tuned'),(63,65,'before-coherence')]:
    assert command(i).startswith(f'cp model.py /tmp/model-{label}.py\n')
    assert command(j).startswith(f'cp /tmp/model-{label}.py model.py\n')
with tempfile.TemporaryDirectory() as td:
    work=Path(td)
    shutil.copyfile(root/'easy-pool'/(a.name+'__round-1')/'environment/model.py',work/'model.py')
    for i in (9,10,17,21,26,30,37,47,51,61):
        script=command(i).split('\npython3 smoke.py')[0].split('\nenv PYTHONPATH')[0]
        if script.startswith('cp '): script=script.split('\n',1)[1]
        script=script.replace('/tmp/adapter-prefix','adapter-prefix')
        subprocess.run(['bash','-ec',script],cwd=work,check=True)
    data=(work/'model.py').read_bytes()
    assert data.startswith((work/'adapter-prefix').read_bytes())
    dest=a/'a-controls/r1_winner/model.py'
    if dest.exists(): assert data==dest.read_bytes()
    else: dest.write_bytes(data)
    print(hashlib.sha256(data).hexdigest())
