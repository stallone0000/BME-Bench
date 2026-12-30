"""Reconstruct only the two module writes. Run from the control directory on the recorded trajectory."""
import sys, json, re, subprocess
steps=json.load(open(sys.argv[1]))['steps']
for s in steps:
    i=s['step_id']
    if i not in (10,12,19,23,32,39,48,63,67,71,73,77,80,84,89,91,96,103,111,113,117,123,129,136,138,142):
        continue
    js=s['tool_calls'][0]['arguments']['input']
    cmd=js.split('cmd:`')[1].split('`')[0]
    assert '$'+'{' not in cmd
    cmd=cmd.replace('\\\\','\\')
    if i==23:
        cmd=cmd.splitlines()[0]
    elif i in (10,12):
        cmd=cmd[cmd.index('cat > '):].split('\nPY\n')[0]+'\nPY'
    else:
        cmd=cmd[cmd.index("python3 - <<'PY'"):].split('\nPY\n')[0]+'\nPY'
    print(i,len(cmd),cmd.splitlines()[:2],flush=True)
    open('edit-%03d.sh'%i,'w').write(cmd+'\n')
