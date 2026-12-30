from pathlib import Path
import re,sys
p=Path('prepare.py')
v=iter(sys.argv[1:])
s=re.sub(r"\('(0\.\d+)','0\.\d+'\)",lambda m:"('%s','%s')"%(m[1],next(v)),p.read_text())
p.write_text(s)
