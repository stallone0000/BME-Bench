"""Rebuild the submitted sources from the successful run's edit steps."""
from pathlib import Path
import json, subprocess, tempfile, shutil
root=Path(__file__).resolve().parent
dst=root/'a-controls/r0_winner'
trial=Path(json.loads((root/'HARBOR-SOL62M-R0.json').read_text())['attempts'][0]['trial_dir'])
steps=json.loads((trial/'agent/trajectory.json').read_text())['steps']
with tempfile.TemporaryDirectory() as tmp:
    for name in ('vertex_labeling_util.py','v_optimizer.py'):
        shutil.copy(root.parents[1]/'easy-pool'/(root.name+'__round-0')/'environment'/name,tmp)
    for i in (10,11,12,16,35,46,53,59):
        js=steps[i]['tool_calls'][0]['arguments']['input']
        cmd=js.split(chr(96))[1].replace(chr(92)*2,chr(92))
        if i>=16: cmd=cmd.split('\nPY\n')[0]+'\nPY'
        cmd=cmd.split('\npython3 smoke.py')[0].replace('/tmp/','./')
        subprocess.run(['bash','-ec',cmd],cwd=tmp,check=True)
    for name in ('vertex_labeling_util.py','v_optimizer.py','dissemination.py','dissemination_kernel.cpp'):
        shutil.copy(Path(tmp)/name,dst)
