import shutil,sys
from pathlib import Path
a=Path(__file__).resolve().parent.parent
t=a.parents[1]/'tasks'/a.name
target=a/'panel'/'fresh'
shutil.copytree(t/'tests',target,dirs_exist_ok=True)
for name,old,new in [('scans.py','843722','39174652'),('grade.py','990224','8135063')]:
 f=target/name
 assert f.read_text().count(old)==1
 f.write_text(f.read_text().replace(old,new))
