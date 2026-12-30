from pathlib import Path
from hashlib import sha256
import re
t=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).parent.name
out={}
for name in ('channels','window','spatial'):
    data=(t/'environment'/(name+'.py')).read_bytes()
    if name=='spatial':
        a,b,c=data.partition(b'    # Extension point\n')
        assert b
        data=a+b
    out[name]=sha256(data).hexdigest()
p=t/'tests/grade.py'
p.write_text(re.sub('^FROZEN = .+$','FROZEN = '+repr(out),p.read_text(),flags=re.M))
