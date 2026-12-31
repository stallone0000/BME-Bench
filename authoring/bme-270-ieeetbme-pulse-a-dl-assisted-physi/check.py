from summary import *
import os,hashlib,subprocess,tomllib
assert not (t/'environment/docker-compose.yaml').exists()
assert all(os.access(p,os.X_OK) for p in [t/'solution/solve.sh',t/'tests/test.sh'])
for f in t.rglob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
for f in t.rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
for f in ['engine','model_utils','models']:
    b=(t/'environment'/(f+'.py')).read_bytes()
    k=f.upper()
    if k!='ENGINE':
        k+='_PREFIX'
        b=b[:assignment(k+'_LEN')]
    assert hashlib.sha256(b).hexdigest()==assignment(k+'_SHA256')
s=(t/'environment/CONTRACT.md').read_text()
rows=[tuple(float(x) for x in line.split('|')[2:4]) for line in s.split('|---|---:|---:|')[1].strip().splitlines()]
assert rows==list(limits.values())
assert tomllib.loads((t/'task.toml').read_text())['verifier']==dict(timeout_sec=600)
for h,f in [line.split() for line in (d/'PUBLIC-HANDOFF.md').read_text().split('```text\n')[1].split('```')[0].splitlines()]:
    assert hashlib.sha256((t/f).read_bytes()).hexdigest()==h
print('File, structural, syntax and threshold checks passed')
