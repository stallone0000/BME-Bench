from pathlib import Path
import os,hashlib,re
t=Path(os.environ["t"])
def digest(b):return hashlib.sha256(b).hexdigest()
lock={}
starters={}
for f in (t/'environment').glob('*.py'):
    b=f.read_bytes()
    if b'# Extension boundary' in b:
        starters[f.name]=digest(b)
        b=b.split(b'# Extension boundary')[0]
    lock[f.name]=digest(b)
f=t/'tests/grade.py'
s=f.read_text()
for key, val in [('FROZEN',lock),('STARTER',starters)]:
    s=re.sub('^'+key+' = .*',key+' = '+repr(val),s,flags=re.M)
f.write_text(s)
