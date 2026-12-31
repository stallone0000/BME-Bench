from pathlib import Path
import secrets,shutil
here=Path(__file__).resolve().parent
a=here.parent
t=a.parents[1]/'tasks'/a.name
dest=here/'blind'
shutil.copytree(t/'tests',dest)
seed=9000000000+secrets.randbelow(100000000)
(here/'blind_seed').write_text(str(seed)+'\n')
p=dest/'verify.py'
p.write_text(p.read_text().replace('127900000',str(seed)).replace('TRIPLETS_PER_REGIME = 256','TRIPLETS_PER_REGIME = 512').replace('256 Triplets = 1024','512 Triplets = 2048'))
