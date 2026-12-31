"""Copy the locked tests and change only the twelve independent subject seeds."""
import secrets,sys,shutil,re
from pathlib import Path
w=Path(__file__).resolve().parent
src=w.parents[3]/'tasks'/w.parents[1].name/'tests'
dst=w/sys.argv[1]
shutil.copytree(src,dst)
offset=int(sys.argv[2]) if len(sys.argv)>2 else secrets.randbelow(2**31-1)+1
p=dst/'phantom_sim.py'
s,n=re.subn(r'            seed=(\d+),',lambda m:f'            seed={int(m[1])+offset},',p.read_text())
assert n==12
p.write_text(s)
(w/(dst.name+'.offset')).write_text(str(offset)+'\n')
