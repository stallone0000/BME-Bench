import sys,hashlib
from pathlib import Path
root=Path(sys.argv[1])
def digests(paths):
    return repr({p:hashlib.sha256((root/'environment'/p).read_bytes()).hexdigest() for p in paths})
v=root/'tests/verify.py'
lines=v.read_text().splitlines()
for i,l in enumerate(lines):
    if l.startswith('LOCKED ='):
        lines[i]='LOCKED = '+digests(['pipeline.py','evaluation/metrics.py','evaluation/__init__.py','preprocessing/__init__.py'])
    if l.startswith('START ='):
        lines[i]='START = '+digests(['evaluation/evaluate.py','preprocessing/norm_ss_coregistration.py'])
v.write_text('\n'.join(lines)+'\n')
