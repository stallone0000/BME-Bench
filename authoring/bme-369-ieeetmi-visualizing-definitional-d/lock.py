from pathlib import Path
import hashlib
a=Path(__file__).parent
t=a.parents[1]/'tasks'/a.name
e=t/'environment'
files=[]
for path in sorted(e.rglob('*.m')):
    if path.name=='smoke.m':continue
    raw=path.read_bytes()
    if path.name=='jointSpace.m':
        fixed,marker,edit=raw.partition(b'% EDIT BELOW\n')
        raw=fixed+marker
        start=hashlib.sha256(edit).hexdigest()
    files.append(hashlib.sha256(raw).hexdigest()+'  '+str(path.relative_to(e)))
(t/'tests/fixed').write_text('\n'.join(files)+'\n')
p=t/'tests/grade.py'
s=p.read_text()
if 'START=' not in s:
    p.write_text(s.replace('ENTRY=',f'START="{start}"\nENTRY='))
