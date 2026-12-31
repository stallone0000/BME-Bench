import secrets,shutil,sys
from pathlib import Path
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
out=r/sys.argv[1]
seed=str(secrets.randbelow(2**56)+2**57)
shutil.copytree(t/'tests',out)
f=out/'workloads.py'
assert f.read_text().count('279200000')==1
f.write_text(f.read_text().replace('279200000',seed))
print(seed)
