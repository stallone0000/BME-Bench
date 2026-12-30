"""Prepare another copy of the locked verifier changing only the four PRNG seeds."""
import sys,re,shutil
from pathlib import Path
a=Path(__file__).resolve().parent
tests=a.parents[1]/'tasks'/a.name/'tests'
dest=a/sys.argv[1]
seed=int(sys.argv[2])
shutil.copytree(tests,dest,dirs_exist_ok=True)
s=(tests/'scenarios.py').read_text()
for k in range(4):
    s=s.replace('"seed": '+str(720187+k)+',','"seed": '+str(seed+k)+',')
(dest/'scenarios.py').write_text(s)
