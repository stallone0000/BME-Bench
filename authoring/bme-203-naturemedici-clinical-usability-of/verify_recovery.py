"""Check that the frozen submission is the result of the archived edit sequence."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

base = Path(__file__).resolve().parent
root = base.parents[1]
job = root/'synth/harbor-jobs/bme-sol-bme-203-naturemedici-cli-r0-a1-1798619323'
trace, = job.rglob('rollout*.jsonl')
assert hashlib.sha256(trace.read_bytes()).hexdigest() == '7fdff6d5d9ed53025cb503e496ff5cb59d41410ff9576e9d6cfd16a24461069f'
inputs = [data['input'] for line in trace.read_text().splitlines()
          if (data:=json.loads(line)['payload']).get('type')=='custom_tool_call']
commands = {q['item']['id']:shlex.split(q['item']['command'])[2]
            for l in next(job.rglob('codex.txt')).read_text().splitlines()
            if l.startswith('{"type":"item.completed"') and (q:=json.loads(l))['item']['type']=='command_execution'}
with tempfile.TemporaryDirectory() as td:
    dst = Path(td)
    shutil.copyfile(root/'easy-pool'/(base.name+'__round-0')/'environment/att_mil.py',dst/'att_mil.py')
    # The solver undid the experiment in call 17 at the start of call 21.
    # Skip both that experiment and the snapshot restore. Omit builds,
    # temporary backups and test executions, retaining all source edits.
    for i,item in zip((3,4,8,11,15,21,24,29),(10,12,20,24,33,44,53,63)):
        shell=inputs[i].split('cmd:`')[1].split('`')[0].replace('\\\\','\\')
        assert shell == commands[f'item_{item}'],i
        assert shell+'\n' == (base/'r1-logs/recovery'/f'{i}.sh').read_text()
        shell=shell.split('\ng++')[0]
        if i==29:
            shell=shell.split('\nPY\n')[0]+'\nPY'
        edit='\n'.join(line for line in shell.splitlines() if not line.startswith('cp '))
        subprocess.run(['bash','-eu'],input=edit+'\n',text=True,cwd=td,check=True)
    for name in ('att_mil.py','panel_allocation.py','panel_search.cpp'):
        data=(dst/name).read_bytes()
        assert data == (base/'a-controls/r0_winner'/name).read_bytes()
        print(hashlib.sha256(data).hexdigest(),name)
