from commands import *
import subprocess, json, re
from pathlib import Path
from shutil import copyfile
dest=Path(__file__).resolve().parent/'a-controls/r0_winner'
os.chdir(dest)
copyfile(Path(os.environ["t"]).parents[1]/"easy-pool"/(dest.parents[1].name+"__round-0")/'environment/evaluation/evaluate.py','evaluation/evaluate.py')
for i,c in session():
 if i in [38,339]:
  patch=json.JSONDecoder().raw_decode(c.split('apply_patch(')[1])[0]
  r=subprocess.run(['apply_patch'],input=patch,text=True)
  r.check_returncode()
 if i in [49,99,143,195,218,237,276,293,322,414,435]:
  cmd=c.split("cmd:`")[1].split("`")[0].replace('\\\\','\\')
  if i in [99,143,414]:
   cmd=next(l for l in cmd.splitlines() if l.startswith("sed -i"))
  else:
   cmd=cmd[cmd.index('cat >' if i==49 else "python3 - <<"):].split('\nPY\n')[0]+'\nPY'
  subprocess.run(['bash','-ec',cmd],check=True)
