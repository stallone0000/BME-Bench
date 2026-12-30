"""Recreate the final session from the logged write operations only."""
import json,sys,subprocess,shutil
from pathlib import Path
a=Path(__file__).resolve().parents[2]
archive=a.parents[1]/'easy-pool'/(a.name+'__round-1')
dest=a/'a-controls'/'r1_winner'
src=next(Path(sys.argv[1]).glob('agent/sessions/*/*/*/*.jsonl'))
items=[json.loads(x)['payload'].get('item',{}) for x in src.read_text().splitlines()]
cmds=[p['command'][-1] for p in items if p.get('type')=='CommandExecution']
shutil.copy(archive/'environment/spatial.py',dest)
for i in (2,4,5,7,8,12,13):
    # The temporary ten-state experiment was restored from the v5 backup.
    cmd=cmds[i]
    if i==2: cmd=cmd.split('python3 /workspace/smoke.py')[0]
    elif i in (8,12): cmd=next(x for x in cmd.splitlines() if x.startswith('sed -i'))
    else: cmd=cmd[cmd.index("python3 - <<'PY'"):].split('\nPY\n')[0]+'\nPY'
    subprocess.run(['bash','-ec',cmd],check=True,cwd=dest)
change=next(p['changes'] for p in items if p.get('type')=='FileChange')
patch='--- reconstruction.py\n+++ reconstruction.py\n'+change['/workspace/reconstruction.py']['unified_diff']+'\n'
subprocess.run(['patch','-F0','-p0'],cwd=dest,input=patch,text=True,check=True)
