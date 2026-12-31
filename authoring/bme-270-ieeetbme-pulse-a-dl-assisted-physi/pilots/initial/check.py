from summary import *
import os,hashlib,subprocess
assert len([f for f in t.rglob('*') if f.is_file()])==41
assert not (t/'environment/docker-compose.yaml').exists()
assert all(os.access(p,os.X_OK) for p in [t/'solution/solve.sh',t/'tests/test.sh'])
for f in t.rglob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
for f in t.rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
for h,n in (line.split() for line in (t/'tests/frozen').read_text().splitlines()):
    assert hashlib.sha256((t/'environment'/n).read_bytes().split(b'# Extension boundary')[0]).hexdigest()==h
s=(t/'environment/CONTRACT.md').read_text()
rows=[[float(x) for x in line.split('|')[2:4]] for line in s.split('|---|---:|---:|')[1].strip().splitlines()]
assert [list(r) for r in zip(*rows)]==limits
print('file, structural, syntax and threshold checks passed')
