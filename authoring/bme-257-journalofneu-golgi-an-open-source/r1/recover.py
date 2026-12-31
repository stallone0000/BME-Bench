import json,shlex,sys,pathlib
for line in open(sys.argv[1]+'/agent/codex.txt'):
 x=json.loads(line).get('item',{})
 if x.get('type')!='command_execution' or x.get('exit_code')==None: continue
 i=int(x['id'][5:])
 # Other edits restored their input from a backup. Item 42 restored
 # the file unchanged from 35 before applying its own changes.
 if i not in [8,18,21,24,31,35,42,45,51,54,58]:continue
 cmd=shlex.split(x['command'])[2]
 cmd=cmd.split('\nOPENBLAS')[0].split('\npython3 smoke')[0].split('\nsed -e \'/mm')[0]
 print('#',i)
 print('\n'.join(l for l in cmd.splitlines() if not l.startswith('cp ')))
