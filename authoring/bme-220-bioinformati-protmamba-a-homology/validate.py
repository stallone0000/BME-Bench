import secrets,sys,shutil
from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]/'tasks'/a.name
name=sys.argv[1]
dest=a/'r1'/('tests-'+name)
seedfile=a/'r1'/(name+'.seed')
if not seedfile.exists(): seedfile.write_text(str(secrets.randbits(63))+'\n')
seed=int(seedfile.read_text())
shutil.copytree(root/'tests',dest,dirs_exist_ok=True)
p=dest/'verify_hidden.py'
s=p.read_text()
assert s.count('731670113')==1
p.write_text(s.replace('731670113',str(seed)))
print(dest)
