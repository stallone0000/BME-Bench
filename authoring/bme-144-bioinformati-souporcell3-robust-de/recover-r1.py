"""Recover module-writing fragments from the archived commands in order."""
import sys,json,pathlib
steps=json.load(open(sys.argv[1]))['steps']
for s in steps:
    i=s['step_id']
    if i not in (10,11,32,34,45,53,61,63,73,77,81,87,92,96,101):
        continue
    js=s['tool_calls'][0]['arguments']['input']
    cmd=js.split('cmd:`')[1].split('`')[0]
    assert '$'+'{' not in cmd
    cmd=cmd.replace('\\\\','\\')
    if i in (10,11):
        cmd=cmd[cmd.index('cat > '):].split('\nPY')[0]+'\nPY'
    else:
        cmd=cmd[cmd.index("python3 - <<'PY'"):].split('\nPY')[0]+'\nPY'
    print(cmd)
