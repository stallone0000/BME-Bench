from pathlib import Path
import sys,hashlib,re
t=Path(sys.argv[1])
h={}
for f,m in [('__init__',None),('utils',None),('fim',b'def pack('),('modules',b'def compress(')]:
 data=(t/'environment/core'/(f+'.py')).read_bytes()
 h[f]=hashlib.sha256(data.split(m)[0] if m else data).hexdigest()
p=t/'tests/verify.py'
p.write_text(re.sub('^HASHES = .*','HASHES = '+repr(h),p.read_text(),flags=re.M))
