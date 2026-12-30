from pathlib import Path
import re,hashlib
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
p=task/'tests/verify.py'
s=p.read_text()
for name in ('pulse.py','spatial.py','bench.py','calibration.npy'):
    digest=hashlib.sha256((task/'environment'/name).read_bytes()).hexdigest()
    s,n=re.subn(r'''(["']'''+re.escape(name)+r'''["']:\s*["'])[0-9a-f]{64}''',lambda m:m[1]+digest,s)
    assert n==1
p.write_text(s)
