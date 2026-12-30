"""Reconstruct the three submitted modules using just the file-edit portions of ATIF."""
from pathlib import Path
import subprocess, shutil, json, hashlib
here=Path(__file__).resolve().parent
root=here.parents[3]
trial=root/'synth/harbor-jobs/bme-sol-bme-182-neurips-from-hea-r1-a1-1798616804/bme-182-neurips-from-heartbeat-t__rYHyArB'
trajectory=trial/'agent/trajectory.json'
print(trajectory.name,hashlib.sha256(trajectory.read_bytes()).hexdigest())
for name in ('acquisition.py','ecg_mesh_model.py'):
    shutil.copyfile(root/'easy-pool'/(here.parents[1].name+'__round-1')/'environment'/name,here/name)
files=['acquisition.py','ecg_mesh_model.py','ventricular_filter.py']
for step in json.loads(trajectory.read_text())['steps']:
    i=step['step_id']
    if i not in (10,11,12,24,32,38,40,42,46,49,56,60,64): continue
    raw=step['tool_calls'][0]['arguments']['input'].split('`')[1]
    cmd=raw.replace(r'\\','\\')
    for end in ('OPENBLAS_NUM_THREADS=', 'PYTHONPATH=', 'python3 -m py_compile', 'cat >/tmp/', 'python3 smoke.py'):
        cmd=cmd.split('\n'+end)[0]
    print(i,cmd.splitlines()[0])
    subprocess.run(['bash','-ec',cmd],cwd=here,check=True)
    if i==49:
        assert [(here/n).stat().st_size for n in files]==[8301,3554,26723]
for name in files:
    print(name,hashlib.sha256((here/name).read_bytes()).hexdigest())
