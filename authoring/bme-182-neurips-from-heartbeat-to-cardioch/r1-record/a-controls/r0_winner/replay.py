"""Recreate the submitted files from the successful agent session."""
from pathlib import Path
import json, subprocess, shutil, re, hashlib
here=Path(__file__).resolve().parent
root=here.parents[3]
trial=root/'synth/harbor-jobs/bme-sol-bme-182-neurips-from-hea-r0-a1-1798610353/bme-182-neurips-from-heartbeat-t__P36oC3t'
session,=(trial/'agent/sessions').rglob('*.jsonl')
print(session.name,hashlib.sha256(session.read_bytes()).hexdigest())
p=[json.loads(l)['payload']['input'] for l in session.read_text().splitlines() if 'input' in json.loads(l)['payload']]
for name in ('acquisition.py','ecg_mesh_model.py'):
    shutil.copyfile(root/'easy-pool'/(here.parents[1].name+'__round-0')/'environment'/name,here/name)
for i in (3,4,11,16,19,22,26,30,33,36):
    cmd=p[i].split('`')[1].replace(r'\\','\\')
    cmd=cmd.split('\npython3 smoke.py')[0].split("\npython3 - <<'PY'\nimport smoke")[0]
    print(i,cmd.splitlines()[0])
    subprocess.run(['bash','-ec',cmd],cwd=here,check=True)
for name in ('acquisition.py','ecg_mesh_model.py'):
    print(name,hashlib.sha256((here/name).read_bytes()).hexdigest())
