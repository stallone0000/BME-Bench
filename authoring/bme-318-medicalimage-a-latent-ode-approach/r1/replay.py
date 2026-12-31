import json,glob,pathlib
p=next(pathlib.Path('../../synth/harbor-jobs').glob('bme-sol-bme-318-medicalimage-a-l-r0-a1-1798718366/*/agent/sessions/*/*/*/*jsonl'))
cmds=[]
for line in p.open():
 d=json.loads(line)['payload']
 if d.get('type')!='custom_tool_call': continue
 s=d['input']
 if "p=Path('modules.py')" in s or "cp modules.py /tmp/modules_edges" in s:
    cmd=s.split('cmd:`')[1].split('`')[0].replace('\\\\','\\')
    if "modules_edges" in cmd:cmd=cmd.splitlines()[1]
    else:cmd=cmd[cmd.index("python3 - <<"):cmd.index('python3 smoke.py') if 'python3 smoke.py' in cmd else cmd.index('OPENBLAS_NUM_THREADS')]
    cmds.append(cmd)
assert len(cmds)==5
pathlib.Path('a-controls/r0_winner/replay.sh').write_text('set -eu\n'+'\n'.join(cmds)+'\n')
