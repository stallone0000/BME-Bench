"""Replay only the file-writing parts of archived workspace edits."""
from pathlib import Path
import json,sys
record=json.load(open(sys.argv[1]))
for s in record['steps']:
    n=s['step_id']
    if n not in (10,11,14,20,24,27,43,52,53,59):
        continue
    command=s['tool_calls'][0]['arguments']['input'].split('cmd:',1)[1]
    if n==10:
        command=json.JSONDecoder().raw_decode(command)[0]
    else:
        command=command.split('`')[1].replace('\\\\','\\')
    edit=command.split("<<'PY'\n")[1].split('\nPY')[0]
    if n<12:
        Path(command.split()[2]).write_text(edit+'\n')
    else:
        exec(edit)
