from pathlib import Path
import shutil, secrets,sys,hashlib
p=Path(sys.argv[1])
dest=Path(sys.argv[2])
shutil.copytree(p/'tests',dest)
seed=secrets.randbelow(90000000)+10000000
f=dest/'grade.py'
print('frozen grader',hashlib.sha256(f.read_bytes()).hexdigest(),'new base seed',seed)
f.write_text(f.read_text().replace('940117',str(seed)).replace('942117',str(seed+2000)))
